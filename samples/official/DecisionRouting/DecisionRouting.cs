#:package Microsoft.Extensions.AI@11.0.0-decisions.3
#:package Microsoft.Extensions.AI.OpenAI@11.0.0-decisions.3
#:package Azure.Identity@1.17.1
#:property TargetFramework=net10.0
#:property PublishAot=false
#:property RestorePackagesWithLockFile=false
#:property NoWarn=$(NoWarn);MEAI001;OPENAI001

using System.ClientModel.Primitives;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text.Json.Serialization;
using Azure.Identity;
using Microsoft.Extensions.AI;
using OpenAI;

const string usage = """
    Decision routing: dotnet run --file samples\official\DecisionRouting\DecisionRouting.cs
    Environment:
      AZURE_OPENAI_ENDPOINT             Resource endpoint, e.g. https://<resource>.cognitiveservices.azure.com
      AZURE_OPENAI_DECISION_DEPLOYMENT  Decision model deployment, e.g. gpt-6-luna
      AZURE_OPENAI_CHAT_DEPLOYMENT      Chat model deployment that supports reasoning effort, e.g. gpt-6.1-sol
    Authentication uses DefaultAzureCredential (for example, az login).
    """;

string? endpoint = Environment.GetEnvironmentVariable("AZURE_OPENAI_ENDPOINT");
string? decisionDeployment = Environment.GetEnvironmentVariable("AZURE_OPENAI_DECISION_DEPLOYMENT");
string? chatDeployment = Environment.GetEnvironmentVariable("AZURE_OPENAI_CHAT_DEPLOYMENT");
if (args is ["--help"] ||
    !Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? endpointUri) || endpointUri.Scheme != Uri.UriSchemeHttps ||
    string.IsNullOrWhiteSpace(decisionDeployment) || string.IsNullOrWhiteSpace(chatDeployment))
{
    Console.Error.WriteLine(usage);
    return args is ["--help"] ? 0 : 2;
}

OpenAIClient openAI = new(
    new BearerTokenPolicy(new DefaultAzureCredential(), "https://ai.azure.com/.default"),
    new OpenAIClientOptions { Endpoint = new Uri(endpointUri, "/openai/v1") });
using IDecisionClient decisions = openAI.GetDecisionsClient().AsIDecisionClient(decisionDeployment);

// One chat model, two routes that differ only in reasoning effort. The wrappers share the same inner client,
// which this sample owns and disposes; the routing client does not dispose the clients it selects.
using IChatClient chatModel = openAI.GetResponsesClient().AsIChatClient(chatDeployment);
IChatClient fast = chatModel.AsBuilder()
    .ConfigureOptions(options => options.Reasoning = new ReasoningOptions { Effort = ReasoningEffort.Low })
    .Build();
IChatClient deep = chatModel.AsBuilder()
    .ConfigureOptions(options => options.Reasoning = new ReasoningOptions { Effort = ReasoningEffort.High })
    .Build();

DecisionDefinition<RouteDecision> routeDefinition = DecisionDefinition<RouteDecision>.Create(
    builder => builder.BinaryProbability(
        result => result.DeepProbability,
        "Does answering this request need careful, multi-step reasoning, such as math, planning, code, or weighing tradeoffs?"),
    RoutingJson.Default.Options);

const double DeepThreshold = 0.5;
IChatClient defaultRoute = deep; // When the decision model cannot judge a request, prefer quality over cost.
RouteTrace? lastRoute = null;    // The sample sends one request at a time, so the last trace belongs to the last request.

using IChatClient router = RoutingChatClient.Create(async (context, cancellationToken) =>
{
    string? text = context.Messages.LastOrDefault(message => message.Role == ChatRole.User)?.Text;
    if (string.IsNullOrWhiteSpace(text))
    {
        lastRoute = new RouteTrace(Name(defaultRoute), null, TimeSpan.Zero, null, "no user text");
        return defaultRoute;
    }

    long start = Stopwatch.GetTimestamp();
    try
    {
        DecisionResponse<RouteDecision> decision = await decisions.GetDecisionAsync(
            text, routeDefinition, cancellationToken: cancellationToken);
        IChatClient selected = decision.Result.DeepProbability >= DeepThreshold ? deep : fast;
        lastRoute = new RouteTrace(Name(selected), decision.Result.DeepProbability, Stopwatch.GetElapsedTime(start), decision.Usage, null);
        return selected;
    }
    catch (DecisionUnansweredException ex)
    {
        lastRoute = new RouteTrace(Name(defaultRoute), null, Stopwatch.GetElapsedTime(start), ex.Response.Usage, "unanswered");
        return defaultRoute;
    }
});

byte[] screenshot = await File.ReadAllBytesAsync(Path.Combine(SourceDirectory(), "..", "AzureOpenAI", "declined-payment.png"));
(string Label, ChatMessage Message)[] requests =
[
    ("trivial fact", new(ChatRole.User, "What is the capital of Australia?")),
    ("short rewrite", new(ChatRole.User, "Rewrite this more politely: \"Send me the report now.\"")),
    ("greeting", new(ChatRole.User, "Hi there! How's your day going?")),
    ("borderline", new(ChatRole.User, "Is 1001 a prime number?")),
    ("trick question", new(ChatRole.User, "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?")),
    ("migration plan", new(ChatRole.User, "Plan a zero-downtime migration that renames a column in a 2 TB PostgreSQL table used by a live API.")),
    ("coding task", new(ChatRole.User, "Write a C# method that merges overlapping intervals in a List<(int Start, int End)>, and state its time complexity.")),
    ("image only", new(ChatRole.User, [new DataContent(screenshot, "image/png")])),
];
ChatMessage system = new(ChatRole.System, "Answer concisely, in at most 120 words.");
using var deadline = new CancellationTokenSource(TimeSpan.FromMinutes(10));
CancellationToken ct = deadline.Token;

Console.WriteLine($"== Routed: {decisionDeployment} decides, {chatDeployment} answers with low or high reasoning effort (deep if P >= {DeepThreshold})");
Totals routed = new(), highOnly = new();
foreach (var (label, message) in requests)
{
    lastRoute = null;
    var (response, elapsed) = await TimeAsync(() => router.GetResponseAsync([system, message], cancellationToken: ct));
    RouteTrace route = lastRoute!;
    routed.Add(elapsed, response.Usage, route.DecisionUsage);
    string probability = route.DeepProbability is { } p ? $"P(deep) {p:P0}" : $"default ({route.Note})";
    Console.WriteLine($"[{label}] route {route.Route}, {probability}; decision {route.DecisionElapsed.TotalMilliseconds:F0} ms, " +
        $"chat {(elapsed - route.DecisionElapsed).TotalMilliseconds:F0} ms; {Tokens(response.Usage)}");
    Console.WriteLine($"  {Preview(response.Text)}");
}

Console.WriteLine("\n== High effort only, same requests");
foreach (var (label, message) in requests)
{
    var (response, elapsed) = await TimeAsync(() => deep.GetResponseAsync([system, message], cancellationToken: ct));
    highOnly.Add(elapsed, response.Usage, null);
    Console.WriteLine($"[{label}] chat {elapsed.TotalMilliseconds:F0} ms; {Tokens(response.Usage)}");
}

Console.WriteLine("\n== Totals");
Console.WriteLine($"Routed:    {routed}");
Console.WriteLine($"High only: {highOnly}");
return 0;

string Name(IChatClient client) => ReferenceEquals(client, deep) ? "deep" : "fast";

static async Task<(T Value, TimeSpan Elapsed)> TimeAsync<T>(Func<Task<T>> action)
{
    long start = Stopwatch.GetTimestamp();
    T value = await action();
    return (value, Stopwatch.GetElapsedTime(start));
}

static string Tokens(UsageDetails? usage) => usage is null
    ? "no usage"
    : $"chat tokens {usage.InputTokenCount} in, {usage.OutputTokenCount} out ({usage.ReasoningTokenCount ?? 0} reasoning)";

static string Preview(string text)
{
    string flat = string.Join(' ', text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
    return flat.Length <= 100 ? flat : flat[..100] + "...";
}

static string SourceDirectory([CallerFilePath] string path = "") => Path.GetDirectoryName(path)!;

public sealed record RouteDecision(double DeepProbability);

sealed record RouteTrace(string Route, double? DeepProbability, TimeSpan DecisionElapsed, UsageDetails? DecisionUsage, string? Note);

sealed class Totals
{
    private TimeSpan _elapsed;
    private long _chatIn, _chatOut, _reasoning, _decisionIn;

    public void Add(TimeSpan elapsed, UsageDetails? chat, UsageDetails? decision)
    {
        _elapsed += elapsed;
        _chatIn += chat?.InputTokenCount ?? 0;
        _chatOut += chat?.OutputTokenCount ?? 0;
        _reasoning += chat?.ReasoningTokenCount ?? 0;
        _decisionIn += decision?.InputTokenCount ?? 0;
    }

    public override string ToString() =>
        $"{_elapsed.TotalSeconds:F1} s; chat tokens {_chatIn} in, {_chatOut} out ({_reasoning} reasoning); decision tokens {_decisionIn} in";
}

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
[JsonSerializable(typeof(RouteDecision))]
[JsonSerializable(typeof(string))]
internal sealed partial class RoutingJson : JsonSerializerContext;
