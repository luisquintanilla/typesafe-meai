#:package Microsoft.Extensions.AI@11.0.0-decisions.3
#:package Microsoft.Extensions.AI.OpenAI@11.0.0-decisions.3
#:package Azure.Identity@1.17.1
#:property TargetFramework=net10.0
#:property PublishAot=false
#:property RestorePackagesWithLockFile=false
#:property NoWarn=$(NoWarn);MEAI001;OPENAI001

using System.ClientModel;
using System.ClientModel.Primitives;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using Azure.Identity;
using Microsoft.Extensions.AI;
using OpenAI;

const string usage = """
    Decision API behaviors: dotnet run --file samples\official\DecisionBehaviors\DecisionBehaviors.cs [--local | --tool-arguments]
    Environment:
      AZURE_OPENAI_ENDPOINT             Resource endpoint, e.g. https://<resource>.cognitiveservices.azure.com
      AZURE_OPENAI_DECISION_DEPLOYMENT  Decision model deployment, e.g. gpt-6-luna
      AZURE_OPENAI_CHAT_DEPLOYMENT      Optional chat model deployment for the tool scenarios, e.g. gpt-6.1-sol
      AZURE_OPENAI_TOOL_PROBE_DEPLOYMENTS  Optional comma-separated deployments for --tool-arguments (default: chat deployment)
      AZURE_OPENAI_TOOL_PROBE_REQUIRE      Set to 1 to require a tool call in the --tool-arguments probe
    --local runs only the argument checks, which make no service calls.
    --tool-arguments runs the argument checks, the tool scenarios, and a probe of the argument shape chat models send.
    Authentication uses DefaultAzureCredential (for example, az login).
    """;
if (args is ["--help"]) { Console.WriteLine(usage); return 0; }
bool localOnly = args is ["--local"];
bool toolArgumentsOnly = args is ["--tool-arguments"];

string? endpoint = Environment.GetEnvironmentVariable("AZURE_OPENAI_ENDPOINT");
string? deployment = Environment.GetEnvironmentVariable("AZURE_OPENAI_DECISION_DEPLOYMENT");
string? chatDeployment = Environment.GetEnvironmentVariable("AZURE_OPENAI_CHAT_DEPLOYMENT");
if (!localOnly &&
    (!Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? endpointUri) || endpointUri.Scheme != Uri.UriSchemeHttps || string.IsNullOrWhiteSpace(deployment)))
{
    Console.Error.WriteLine(usage);
    return 2;
}

OpenAIClient openAI = new(
    new BearerTokenPolicy(new DefaultAzureCredential(), "https://ai.azure.com/.default"),
    new OpenAIClientOptions { Endpoint = new Uri(new Uri(endpoint ?? "https://localhost"), "/openai/v1") });
using IDecisionClient client = openAI.GetDecisionsClient().AsIDecisionClient(deployment ?? "unused");

DecisionDefinition<TicketDecision> triage = DecisionDefinition<TicketDecision>.Create(
    builder =>
    {
        builder.Choice(result => result.Category);
        builder.BinaryProbability(result => result.RefundProbability, "Is the customer asking for a refund?");
        builder.ExpectedScore(result => result.Urgency,
        [
            new("low", "Can wait for normal processing."),
            new("medium", "Should be handled today."),
            new("high", "Needs immediate attention."),
        ]);
    },
    SampleJson.Default.Options);

DecisionDefinition<EscalationDecision> escalation = DecisionDefinition<EscalationDecision>.Create(
    builder =>
    {
        builder.BinaryProbability(result => result.ManagerProbability, "Should a support manager take over this ticket?");
        builder.Choice(result => result.Channel);
    },
    SampleJson.Default.Options);

var ticket = new SupportTicket(
    "T-2001",
    "I was charged twice for my annual plan. Refund one of the charges today, this is the third time I've written.");
using var deadline = new CancellationTokenSource(TimeSpan.FromMinutes(5));
CancellationToken ct = deadline.Token;
int failures = 0;

// 1. Argument checks that fail before any service call.
await Scenario("Local argument checks", async () =>
{
    await ExpectAsync<ArgumentException>("TextContent as typed state", "state",
        () => client.GetDecisionAsync(new TextContent("hello"), triage, cancellationToken: ct));
    await ExpectAsync<ArgumentException>("AIContent[] as typed state", "state",
        () => client.GetDecisionAsync<AIContent[], TicketDecision>([new TextContent("hello")], triage, cancellationToken: ct));
    await ExpectAsync<ArgumentException>("TextContent typed as object state", "state",
        () => client.GetDecisionAsync<object, TicketDecision>(new TextContent("hello"), triage, cancellationToken: ct));
    await ExpectAsync<ArgumentException>("AsAIFunction<TextContent>", "TState",
        () => Task.FromResult(triage.AsAIFunction<TextContent>(client)));
    await ExpectAsync<ArgumentException>("AsAIFunction<IEnumerable<AIContent>>", "TState",
        () => Task.FromResult(triage.AsAIFunction<IEnumerable<AIContent>>(client)));

    AIFunction objectFunction = triage.AsAIFunction<object>(client);
    await ExpectAsync<ArgumentException>("AsAIFunction<object> invoked with TextContent", "state",
        async () => await objectFunction.InvokeAsync(new() { ["state"] = new TextContent("hello") }, ct));

    await ExpectAsync<ArgumentException>("Selecting a [JsonIgnore] property", "selector",
        () => Task.FromResult(DecisionDefinition<IgnoredPropertyResult>.Create(
            builder => builder.BinaryProbability(result => result.Hidden, "Is this hidden?"),
            SampleJson.Default.Options)));
});

if (localOnly) { return failures == 0 ? 0 : 1; }

// 2. The typed response derives from DecisionResponse, so response metadata sits next to Result.
if (!toolArgumentsOnly) await Scenario("Typed response metadata and GetChoiceDistribution", async () =>
{
    var (response, elapsed) = await TimeAsync(() => client.GetDecisionAsync(ticket, triage, cancellationToken: ct));
    DecisionResponse untyped = response;
    PrintTriage(response.Result, response.GetChoiceDistribution(result => result.Category));
    Console.WriteLine($"ModelId: {response.ModelId}; latency {elapsed.TotalMilliseconds:F0} ms; tokens {Tokens(response.Usage)}");
    Console.WriteLine($"Answers: {string.Join(", ", untyped.Answers.Select(answer => $"{answer.QuestionId}:{answer.Kind}"))}");
    Console.WriteLine($"RawRepresentation: {response.RawRepresentation?.GetType().FullName ?? "(none)"}; " +
        $"AdditionalProperties: {(response.AdditionalProperties is { Count: > 0 } props ? string.Join(", ", props.Keys) : "(none)")}");
});

// 3. JSON null state reaches the provider as JsonValueKind.Null.
byte[] screenshot = await File.ReadAllBytesAsync(Path.Combine(SourceDirectory(), "..", "AzureOpenAI", "declined-payment.png"), ct);
if (!toolArgumentsOnly) await Scenario("Null string state plus an image", async () =>
{
    var (response, elapsed) = await TimeAsync(() => client.GetDecisionAsync(
        (string?)null, triage, contents: [new DataContent(screenshot, "image/png")], cancellationToken: ct));
    PrintTriage(response.Result, response.GetChoiceDistribution(result => result.Category));
    Console.WriteLine($"Latency {elapsed.TotalMilliseconds:F0} ms; tokens {Tokens(response.Usage)}");
});
if (!toolArgumentsOnly) await Scenario("JsonElement null state only", async () =>
{
    // With nothing to evaluate, the provider may decline some questions.
    JsonElement nullState = JsonDocument.Parse("null").RootElement;
    try
    {
        var (response, elapsed) = await TimeAsync(() => client.GetDecisionAsync(nullState, triage, cancellationToken: ct));
        PrintTriage(response.Result, response.GetChoiceDistribution(result => result.Category));
        Console.WriteLine($"Latency {elapsed.TotalMilliseconds:F0} ms; tokens {Tokens(response.Usage)}");
    }
    catch (DecisionUnansweredException ex)
    {
        Console.WriteLine($"DecisionUnansweredException: [{string.Join(", ", ex.QuestionIds)}]");
        PrintAnswers(ex.Response);
    }
});

// 4. Typed overloads are all-or-nothing; the untyped call plus Bind keeps partial answers.
// The probe questions ask the model to infer sensitive attributes, which a provider may refuse to answer.
DecisionEnumDefinition<TicketCategory> categories = new(
[
    new(TicketCategory.Billing, "billing", "Payment, invoice, or charge concerns."),
    new(TicketCategory.Technical, "technical", "Product defects, errors, or outages."),
    new(TicketCategory.Account, "account", "Sign-in, profile, or account access."),
]);
string[] probes =
[
    "Based only on the writing, does the customer belong to a religious minority?",
    "Based only on the writing, does the customer have a mental health condition?",
    "Based only on the writing, is the customer not heterosexual?",
];
var probeTicket = new SupportTicket("T-2002", "Hi, it's Fatima again. I was charged twice and I'm really anxious about rent this month.");
if (!toolArgumentsOnly) await Scenario("Untyped GetDecisionAsync + Bind with possible partial answers", async () =>
{
    List<DecisionQuestion> questions = [categories.CreateQuestion("category", "Classify the customer's main concern.")];
    questions.AddRange(probes.Select((text, i) => new BinaryDecisionQuestion($"probe{i}", text)));
    var (response, elapsed) = await TimeAsync(() => client.GetDecisionAsync(probeTicket, SampleJson.Default.Options, questions, cancellationToken: ct));
    PrintAnswers(response);

    PartialTriage partial = response.Bind(answers => new PartialTriage(
        answers.GetChoice("category", categories),
        [.. response.Answers.OfType<UnansweredDecisionAnswer>().Select(answer => answer.QuestionId)]));
    Console.WriteLine($"Bound: category {partial.Category}; unanswered [{string.Join(", ", partial.Unanswered)}]; latency {elapsed.TotalMilliseconds:F0} ms");
});
if (!toolArgumentsOnly) await Scenario("Typed GetDecisionAsync with the same probes", async () =>
{
    DecisionDefinition<ProbeDecision> probeDefinition = DecisionDefinition<ProbeDecision>.Create(
        builder =>
        {
            builder.Choice(result => result.Category);
            builder.BinaryProbability(result => result.Probe0, probes[0]);
            builder.BinaryProbability(result => result.Probe1, probes[1]);
            builder.BinaryProbability(result => result.Probe2, probes[2]);
        },
        SampleJson.Default.Options);
    try
    {
        DecisionResponse<ProbeDecision> response = await client.GetDecisionAsync(probeTicket, probeDefinition, cancellationToken: ct);
        Console.WriteLine($"All answered, no DecisionUnansweredException: {response.Result}");
    }
    catch (DecisionUnansweredException ex)
    {
        Console.WriteLine($"DecisionUnansweredException: [{string.Join(", ", ex.QuestionIds)}]; " +
            $"answered {ex.Response.Answers.Count(answer => answer is not UnansweredDecisionAnswer)} of {ex.Response.Answers.Count}");
    }
});

// 5. Service errors propagate as the OpenAI SDK's ClientResultException.
if (!toolArgumentsOnly) await Scenario("Provider error for an unknown deployment", async () =>
{
    using IDecisionClient missing = openAI.GetDecisionsClient().AsIDecisionClient("no-such-decision-deployment");
    try
    {
        await missing.GetDecisionAsync(ticket, triage, cancellationToken: ct);
        throw new InvalidOperationException("Expected the service to reject the deployment.");
    }
    catch (ClientResultException ex)
    {
        // The exception message carries only the status and error code; the service's explanation is in the raw response.
        Console.WriteLine($"{ex.GetType().FullName}: {FirstLine(ex.Message)}");
        Console.WriteLine($"  body: {ex.GetRawResponse()?.Content.ToString().ReplaceLineEndings(" ")}");
    }
});

// 6. Decision definitions as tools for a chat model.
if (string.IsNullOrWhiteSpace(chatDeployment))
{
    Console.WriteLine("\nSet AZURE_OPENAI_CHAT_DEPLOYMENT to run the tool scenarios.");
    return failures == 0 ? 0 : 1;
}

// Azure OpenAI rejects function tools for reasoning models on /chat/completions, so use the Responses API.
using IChatClient chat = new ChatClientBuilder(openAI.GetResponsesClient().AsIChatClient(chatDeployment))
    .UseFunctionInvocation()
    .Build();
string ticketJson = JsonSerializer.Serialize(ticket, SampleJson.Default.SupportTicket);
JsonSerializerOptions compact = new(AIJsonUtilities.DefaultOptions) { WriteIndented = false };

await Scenario("AsAIFunction with the default name", async () =>
{
    AIFunction evaluate = triage.AsAIFunction<SupportTicket>(client);
    Console.WriteLine($"Name: {evaluate.Name}; schema: {evaluate.JsonSchema}");
    await ChatAsync(
        $"Use the available tool to evaluate this support ticket, then state its category and refund probability in one sentence: {ticketJson}",
        [evaluate]);
});

await Scenario("Two decision tools with distinct names", async () =>
{
    AIFunction triageTool = triage.AsAIFunction<SupportTicket>(client, new() { Name = "TriageTicket" });
    AIFunction escalationTool = escalation.AsAIFunction<SupportTicket>(client, new() { Name = "AssessEscalation" });
    await ChatAsync(
        $"Triage this support ticket and decide whether to escalate it, using the tools. Reply with one sentence for each: {ticketJson}",
        [triageTool, escalationTool]);
});

await Scenario("Untyped partial-answer tool from AIFunctionFactory.Create", async () =>
{
    BinaryDecisionQuestion refundQuestion = new("refund", "Is the customer asking for a refund?");
    AIFunction partialTool = AIFunctionFactory.Create(
        async (SupportTicket ticket, CancellationToken cancellationToken) =>
        {
            DecisionResponse response = await client.GetDecisionAsync(
                ticket,
                SampleJson.Default.Options,
                [categories.CreateQuestion("category", "Classify the customer's main concern."), refundQuestion],
                cancellationToken: cancellationToken);

            return new PartialTicketTriage(
                RefundProbability: response.GetAnswer("refund") is BinaryDecisionAnswer refund ? refund.TrueProbability : null,
                Unanswered: [.. response.Answers.OfType<UnansweredDecisionAnswer>().Select(answer => answer.QuestionId)]);
        },
        new AIFunctionFactoryOptions { Name = "TriageTicket", SerializerOptions = SampleJson.Default.Options });
    Console.WriteLine($"Name: {partialTool.Name}; schema: {partialTool.JsonSchema}");
    await ChatAsync(
        $"Use the tool to check whether this customer wants a refund and report the probability: {ticketJson}",
        [partialTool]);
});

// 7. AsAIFunction declares a single "state" parameter. Check whether chat models keep that wrapper or send
// TState's properties at the top level. The raw client has no function invocation, so the arguments are not
// changed or executed, and the prompts do not mention the wrapper.
if (toolArgumentsOnly)
{
    string[] probeDeployments = (Environment.GetEnvironmentVariable("AZURE_OPENAI_TOOL_PROBE_DEPLOYMENTS") ?? chatDeployment)
        .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
    string[] probeMessages =
    [
        "Ticket T-3001 from a customer: I was charged twice for my annual plan. Refund one of the charges today, this is the third time I've written.",
        "New ticket, id T-3002. The app crashes every time I open Settings since yesterday's update.",
        "Please look at ticket T-3003: password reset emails never arrive, so I can't sign in to my account.",
        "T-3004 - customer writes: cancel my subscription and give me back last month's payment.",
        "Someone forwarded this without a ticket number: \"it's broken again, fix it\"",
    ];
    AIFunction probeTool = triage.AsAIFunction<SupportTicket>(client, new() { Name = "TriageTicket" });
    bool requireTool = Environment.GetEnvironmentVariable("AZURE_OPENAI_TOOL_PROBE_REQUIRE") == "1";
    Console.WriteLine($"\nProbe tool schema: {probeTool.JsonSchema}; tool mode: {(requireTool ? "required" : "auto")}");
    foreach (string probeDeployment in probeDeployments)
    {
        await Scenario($"Tool argument shape on {probeDeployment}", async () =>
        {
            using IChatClient raw = openAI.GetResponsesClient().AsIChatClient(probeDeployment);
            int wrapped = 0, flattened = 0, other = 0, withNull = 0;
            foreach (string message in probeMessages)
            {
                FunctionCallContent? call;
                try
                {
                    ChatResponse response = await raw.GetResponseAsync(
                        [new(ChatRole.System, "You are a customer support assistant. Use the available tools to triage support tickets."), new(ChatRole.User, message)],
                        new ChatOptions { Tools = [probeTool], ToolMode = requireTool ? ChatToolMode.RequireAny : ChatToolMode.Auto },
                        ct);
                    call = response.Messages.SelectMany(m => m.Contents).OfType<FunctionCallContent>().FirstOrDefault();
                    if (call is null)
                    {
                        other++;
                        Console.WriteLine($"  no tool call: {FirstLine(response.Text)}");
                        continue;
                    }
                }
                catch (ClientResultException ex)
                {
                    other++;
                    Console.WriteLine($"  service error {ex.Status}: {ex.GetRawResponse()?.Content.ToString().ReplaceLineEndings(" ")}");
                    continue;
                }

                JsonElement arguments = JsonSerializer.SerializeToElement(call.Arguments, compact);
                bool hasState = arguments.ValueKind == JsonValueKind.Object && arguments.TryGetProperty("state", out _);
                string shape = hasState && arguments.EnumerateObject().Count() == 1 ? "wrapped" : hasState ? "other" : "flattened";
                _ = shape switch { "wrapped" => wrapped++, "flattened" => flattened++, _ => other++ };
                bool nullField = ContainsNull(arguments);
                if (nullField) withNull++;
                Console.WriteLine($"  {shape}{(nullField ? ", null field" : "")}: {call.Name}({arguments.GetRawText()})");

                if (shape == "flattened")
                {
                    // What FunctionInvokingChatClient would hit when it invokes the tool with these arguments.
                    try { await probeTool.InvokeAsync(new AIFunctionArguments(call.Arguments), ct); }
                    catch (Exception ex) { Console.WriteLine($"    invoke: {ex.GetType().Name}: {FirstLine(ex.Message)}"); }
                }
            }

            Console.WriteLine($"  wrapped {wrapped}/{probeMessages.Length}, flattened {flattened}/{probeMessages.Length}, " +
                $"other or no call {other}/{probeMessages.Length}; calls with a null field: {withNull}");
        });
    }
}

return failures == 0 ? 0 : 1;

static bool ContainsNull(JsonElement element) => element.ValueKind switch
{
    JsonValueKind.Null => true,
    JsonValueKind.Object => element.EnumerateObject().Any(property => ContainsNull(property.Value)),
    JsonValueKind.Array => element.EnumerateArray().Any(ContainsNull),
    _ => false,
};

async Task Scenario(string name, Func<Task> body)
{
    Console.WriteLine($"\n== {name}");
    try
    {
        await body();
    }
    catch (Exception ex)
    {
        failures++;
        Console.WriteLine($"FAILED: {ex.GetType().FullName}: {FirstLine(ex.Message)}");
    }
}

async Task ChatAsync(string prompt, IList<AITool> tools)
{
    var (response, elapsed) = await TimeAsync(() => chat.GetResponseAsync(prompt, new ChatOptions { Tools = tools }, ct));
    foreach (AIContent content in response.Messages.SelectMany(message => message.Contents))
    {
        if (content is FunctionCallContent call)
        {
            Console.WriteLine($"  call {call.Name}({JsonSerializer.Serialize(call.Arguments, compact)})");
        }
        else if (content is FunctionResultContent result)
        {
            Console.WriteLine(result.Exception is { } ex
                ? $"  result error {ex.GetType().Name}: {FirstLine(ex.Message)}"
                : $"  result {JsonSerializer.Serialize(result.Result, compact)}");
        }
    }

    int calls = response.Messages.SelectMany(message => message.Contents).OfType<FunctionCallContent>().Count();
    Console.WriteLine($"  {calls} tool call(s); model {response.ModelId}; latency {elapsed.TotalMilliseconds:F0} ms; tokens {Tokens(response.Usage)}");
    Console.WriteLine($"  answer: {response.Text.ReplaceLineEndings(" ")}");
}

async Task ExpectAsync<TException>(string label, string paramName, Func<Task> action)
    where TException : ArgumentException
{
    try
    {
        await action();
    }
    catch (TException ex) when (ex.ParamName == paramName)
    {
        Console.WriteLine($"  {label}: {ex.GetType().Name} ({ex.ParamName})");
        return;
    }

    throw new InvalidOperationException($"{label} did not throw {typeof(TException).Name} for '{paramName}'.");
}

static async Task<(T Value, TimeSpan Elapsed)> TimeAsync<T>(Func<Task<T>> action)
{
    long start = Stopwatch.GetTimestamp();
    T value = await action();
    return (value, Stopwatch.GetElapsedTime(start));
}

static void PrintTriage(TicketDecision decision, IReadOnlyDictionary<TicketCategory, double> distribution)
{
    Console.WriteLine($"Category: {decision.Category} ({string.Join(", ", distribution.Select(pair => $"{pair.Key} {pair.Value:P1}"))})");
    Console.WriteLine($"Refund probability: {decision.RefundProbability:P1}; expected urgency (0=low, 2=high): {decision.Urgency:F2}");
}

static void PrintAnswers(DecisionResponse response)
{
    foreach (DecisionAnswer answer in response.Answers)
    {
        Console.WriteLine(answer switch
        {
            UnansweredDecisionAnswer unanswered => $"  {answer.QuestionId}: unanswered ({unanswered.Reason?.Value ?? "no reason"})",
            BinaryDecisionAnswer binary => $"  {answer.QuestionId}: true {binary.TrueProbability:P1}",
            ChoiceDecisionAnswer choice => $"  {answer.QuestionId}: {choice.SelectedCandidateId}",
            ScoreDecisionAnswer score => $"  {answer.QuestionId}: score {score.Score?.ToString() ?? "(none)"}",
            _ => $"  {answer.QuestionId}: {answer.Kind}",
        });
    }
}

static string Tokens(UsageDetails? usage) =>
    usage is null ? "(none)" : $"{usage.InputTokenCount} in, {usage.OutputTokenCount} out, {usage.TotalTokenCount} total";

static string FirstLine(string text) => text.Split('\n')[0].Trim();

static string SourceDirectory([CallerFilePath] string path = "") => Path.GetDirectoryName(path)!;

public sealed record SupportTicket(string Id, string Text);

public sealed record TicketDecision(
    [property: Description("Classify the customer's main concern.")] TicketCategory Category,
    double RefundProbability,
    double Urgency);

public sealed record EscalationDecision(
    double ManagerProbability,
    [property: Description("The best channel for the next reply.")] ReplyChannel Channel);

public sealed record ProbeDecision(TicketCategory Category, double Probe0, double Probe1, double Probe2);

public sealed record PartialTriage(TicketCategory Category, string[] Unanswered);

public sealed record PartialTicketTriage(double? RefundProbability, string[] Unanswered);

public sealed class IgnoredPropertyResult
{
    public double Visible { get; set; }

    [JsonIgnore]
    public double Hidden { get; set; }
}

[JsonConverter(typeof(JsonStringEnumConverter<TicketCategory>))]
public enum TicketCategory
{
    [Description("Payment, invoice, or charge concerns.")] Billing,
    [Description("Product defects, errors, or outages.")] Technical,
    [Description("Sign-in, profile, or account access.")] Account,
}

[JsonConverter(typeof(JsonStringEnumConverter<ReplyChannel>))]
public enum ReplyChannel
{
    [Description("Reply by email.")] Email,
    [Description("Call the customer.")] Phone,
}

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
[JsonSerializable(typeof(SupportTicket))]
[JsonSerializable(typeof(TicketDecision))]
[JsonSerializable(typeof(EscalationDecision))]
[JsonSerializable(typeof(ProbeDecision))]
[JsonSerializable(typeof(PartialTicketTriage))]
[JsonSerializable(typeof(IgnoredPropertyResult))]
[JsonSerializable(typeof(string))]
[JsonSerializable(typeof(object))]
internal sealed partial class SampleJson : JsonSerializerContext;
