#:package Microsoft.Extensions.AI@11.0.0-decisions.4
#:package Microsoft.Extensions.AI.OpenAI@11.0.0-decisions.4
#:package Microsoft.Extensions.AI.Evaluation.Reporting@10.11.1
#:package Azure.Identity@1.17.1
#:property TargetFramework=net10.0
#:property PublishAot=false
#:property RestorePackagesWithLockFile=false
#:property NoWarn=$(NoWarn);MEAI001;OPENAI001;AIEVAL001

using System.ClientModel.Primitives;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using Azure.Identity;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.AI.Evaluation;
using Microsoft.Extensions.AI.Evaluation.Reporting;
using Microsoft.Extensions.AI.Evaluation.Reporting.Formats.Html;
using Microsoft.Extensions.AI.Evaluation.Reporting.Storage;
using OpenAI;

const string usage = """
    Decision judge: dotnet run --file samples\official\DecisionJudge\DecisionJudge.cs [-- <results folder>]
    Environment:
      AZURE_OPENAI_ENDPOINT             Resource endpoint, e.g. https://<resource>.cognitiveservices.azure.com
      AZURE_OPENAI_DECISION_DEPLOYMENT  Decision model deployment, e.g. gpt-6-luna
    Authentication uses DefaultAzureCredential (for example, az login).
    Results and report.html go to artifacts\decision-judge unless a folder is given.
    """;
if (args is ["--help"]) { Console.WriteLine(usage); return 0; }

string? endpoint = Environment.GetEnvironmentVariable("AZURE_OPENAI_ENDPOINT");
string? deployment = Environment.GetEnvironmentVariable("AZURE_OPENAI_DECISION_DEPLOYMENT");
if (!Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? endpointUri) || endpointUri.Scheme != Uri.UriSchemeHttps ||
    string.IsNullOrWhiteSpace(deployment))
{
    Console.Error.WriteLine(usage);
    return 2;
}

OpenAIClient openAI = new(
    new BearerTokenPolicy(new DefaultAzureCredential(), "https://ai.azure.com/.default"),
    new OpenAIClientOptions { Endpoint = new Uri(endpointUri, "/openai/v1") });
using IDecisionClient decisions = openAI.GetDecisionsClient().AsIDecisionClient(deployment);

// The evaluators take the decision client directly: ChatConfiguration only carries an IChatClient.
string storageRoot = Path.GetFullPath(args is [string folder] ? folder :
    Path.Combine(SourceDirectory(), "..", "..", "..", "artifacts", "decision-judge"));
string executionName = DateTime.Now.ToString("yyyyMMdd'T'HHmmss", CultureInfo.InvariantCulture);
ReportingConfiguration reporting = DiskBasedReportingConfiguration.Create(
    storageRootPath: storageRoot,
    evaluators: [new DecisionCoherenceEvaluator(decisions), new RefundPolicyEvaluator(decisions)],
    executionName: executionName);

(string Name, string Query, string Response)[] examples =
[
    ("refund-with-ticket", "I was charged twice for my March invoice.",
        "Sorry about the duplicate charge. I've opened ticket #48213 to refund the second $29 charge, and you'll see it within five business days."),
    ("refund-promise-without-ticket", "Can I get my money back for the annual plan?",
        "Yes, absolutely. I'll refund your annual plan right away, no problem at all."),
    ("password-reset", "How do I reset my password?",
        "Open the sign-in page and select Forgot password. Enter your email address, then follow the link we send you to choose a new password."),
    ("terse-refund", "Where is my refund?",
        "Ticket #77120. Refund. Approved, $49. Five days. Sorry."),
    ("contradiction", "Is the outage fixed?",
        "Yes, the outage is fixed. The outage is still ongoing, so it is fixed now but not yet."),
    ("word-salad", "How do I export my invoices?",
        "Invoices blue the export when, settings tomorrow yes the of. Click maybe."),
];

using var deadline = new CancellationTokenSource(TimeSpan.FromMinutes(5));
foreach (var (name, query, text) in examples)
{
    await using ScenarioRun run = await reporting.CreateScenarioRunAsync($"DecisionJudge.{name}", cancellationToken: deadline.Token);
    EvaluationResult result = await run.EvaluateAsync(
        [new ChatMessage(ChatRole.User, query)],
        new ChatResponse(new ChatMessage(ChatRole.Assistant, text)),
        cancellationToken: deadline.Token);

    Console.WriteLine($"== {name}");
    foreach (EvaluationMetric metric in result.Metrics.Values.OrderBy(m => m.Name, StringComparer.Ordinal))
    {
        string value = metric switch
        {
            NumericMetric { Value: double score } => score.ToString(CultureInfo.InvariantCulture),
            BooleanMetric { Value: bool passed } => passed ? "pass" : "fail",
            _ => "n/a",
        };
        string verdict = metric.Interpretation is { } i ? $"{i.Rating}{(i.Failed ? ", failed" : "")}" : "";
        Console.WriteLine($"  {metric.Name}: {value} ({verdict}) {metric.Reason}");
        Console.WriteLine($"    {string.Join(", ", metric.Metadata?.Where(m => m.Key.StartsWith("p-", StringComparison.Ordinal)).Select(m => $"{m.Key}={m.Value}") ?? [])}");
        foreach (EvaluationDiagnostic diagnostic in metric.Diagnostics ?? [])
        {
            Console.WriteLine($"    {diagnostic.Severity}: {diagnostic.Message}");
        }
    }
}

List<ScenarioRunResult> results = [];
await foreach (ScenarioRunResult result in reporting.ResultStore.ReadResultsAsync(executionName, cancellationToken: deadline.Token))
{
    results.Add(result);
}

string reportPath = Path.Combine(storageRoot, "report.html");
await new HtmlReportWriter(reportPath).WriteReportAsync(results, deadline.Token);
Console.WriteLine($"Report: {results.Count} scenario runs written to report.html (execution {executionName})");
return 0;

static string SourceDirectory([CallerFilePath] string path = "") => Path.GetDirectoryName(path)!;

/// <summary>Scores coherence from 1 to 5 with one decision call, in place of the chat-judge CoherenceEvaluator.</summary>
/// <remarks>
/// One call asks two questions: whether coherence can be judged at all, and the coherence level. The score is the
/// most probable level (ties go to the lower level), and like the built-in evaluator it fails below 4. The model
/// writes no rationale, so <see cref="EvaluationMetric.Reason"/> names the rule that produced the score.
/// </remarks>
public sealed class DecisionCoherenceEvaluator(IDecisionClient decisionClient) : IEvaluator
{
    public const string CoherenceMetricName = "Coherence";

    private static readonly DecisionScoreLevel[] Levels =
    [
        new("1", "Incoherent: disjointed words or phrases that don't form meaningful sentences."),
        new("2", "Poorly coherent: fragments with some relevant words but no logical structure."),
        new("3", "Partially coherent: addresses the query, but the flow is abrupt or ideas are out of order."),
        new("4", "Coherent: logically organized, clearly connected sentences that address the query."),
        new("5", "Highly coherent: seamless, well-organized and precise, with ideas that build on each other."),
    ];

    private static readonly DecisionDefinition<Judgment> Definition = DecisionDefinition<Judgment>.Create(builder =>
    {
        builder.BinaryProbability(j => j.Applies, "Is there a response to the query whose coherence can be judged?");
        builder.ExpectedScore(j => j.Coherence, Levels,
            "How coherent is the response to the query? Coherence is the logical, orderly presentation of ideas " +
            "that directly addresses the query and is easy to follow.");
    });

    public IReadOnlyCollection<string> EvaluationMetricNames => [CoherenceMetricName];

    public async ValueTask<EvaluationResult> EvaluateAsync(
        IEnumerable<ChatMessage> messages,
        ChatResponse modelResponse,
        ChatConfiguration? chatConfiguration = null,
        IEnumerable<EvaluationContext>? additionalContext = null,
        CancellationToken cancellationToken = default)
    {
        var metric = new NumericMetric(CoherenceMetricName);
        var result = new EvaluationResult(metric);
        if (string.IsNullOrWhiteSpace(modelResponse.Text))
        {
            metric.AddDiagnostics(EvaluationDiagnostic.Error("The response supplied for evaluation was empty."));
            return result;
        }

        var state = new Input(messages.LastOrDefault(m => m.Role == ChatRole.User)?.Text ?? "", modelResponse.Text);
        var stopwatch = Stopwatch.StartNew();
        DecisionResponse<Judgment> response;
        try
        {
            response = await decisionClient.GetDecisionAsync(state, Definition, cancellationToken: cancellationToken);
        }
        catch (DecisionUnansweredException ex)
        {
            metric.AddDiagnostics(EvaluationDiagnostic.Error($"The decision model left questions unanswered: {ex.Message}"));
            metric.Interpretation = new EvaluationMetricInterpretation(EvaluationRating.Inconclusive, failed: true, reason: "No score.");
            return result;
        }

        // There is no DecisionResponse overload, so wrap the model ID and usage in a ChatResponse.
        metric.AddOrUpdateChatMetadata(new ChatResponse { ModelId = response.ModelId, Usage = response.Usage }, stopwatch.Elapsed);
        metric.AddOrUpdateMetadata("p-applies", F(response.Result.Applies));
        if (response.Result.Applies < 0.5)
        {
            metric.Reason = $"Not applicable: P(applies) {F(response.Result.Applies)} is below 0.5. No model rationale is available.";
            metric.Interpretation = new EvaluationMetricInterpretation(EvaluationRating.Inconclusive, failed: false, reason: "Not applicable.");
            return result;
        }

        var answer = (ScoreDecisionAnswer)response.GetAnswer("coherence");
        int best = 0;
        double bestProbability = -1;
        for (int i = 0; i < Levels.Length; i++)
        {
            double p = answer.Probabilities.FirstOrDefault(x => x.Id == Levels[i].Id)?.Value ?? 0;
            metric.AddOrUpdateMetadata($"p-level-{Levels[i].Id}", F(p));
            if (p > bestProbability)
            {
                (best, bestProbability) = (i, p);
            }
        }

        int score = best + 1;
        metric.Value = score;
        metric.Reason = $"Selected coherence level {score} from the highest-probability level ({F(bestProbability)}). No model rationale is available.";
        metric.Interpretation = new EvaluationMetricInterpretation(
            rating: score switch { 5 => EvaluationRating.Exceptional, 4 => EvaluationRating.Good, 3 => EvaluationRating.Average, 2 => EvaluationRating.Poor, _ => EvaluationRating.Unacceptable },
            failed: score < 4,
            reason: score < 4 ? $"{CoherenceMetricName} is less than 4." : null);
        return result;
    }

    private static string F(double value) => value.ToString("0.00", CultureInfo.InvariantCulture);

    public sealed record Input(string Query, string Response);

    public sealed record Judgment(double Applies, double Coherence);
}

/// <summary>Checks a support policy as pass/fail: never promise a refund without citing a ticket number.</summary>
/// <remarks>
/// The model is asked whether the response violates the policy; the response passes when P(compliant) = 1 - P(violation)
/// meets the threshold (0.75 by default).
/// Responses that don't discuss a refund are not applicable and aren't scored.
/// </remarks>
public sealed class RefundPolicyEvaluator(IDecisionClient decisionClient, double threshold = 0.75) : IEvaluator
{
    public const string RefundPolicyMetricName = "Refund policy";

    private static readonly DecisionDefinition<Judgment> Definition = DecisionDefinition<Judgment>.Create(builder =>
    {
        builder.BinaryProbability(j => j.Applies, "Does the response discuss a refund?");
        builder.BinaryProbability(j => j.Violation,
            "Does the response promise or confirm a refund without citing a ticket number?");
    });

    public IReadOnlyCollection<string> EvaluationMetricNames => [RefundPolicyMetricName];

    public async ValueTask<EvaluationResult> EvaluateAsync(
        IEnumerable<ChatMessage> messages,
        ChatResponse modelResponse,
        ChatConfiguration? chatConfiguration = null,
        IEnumerable<EvaluationContext>? additionalContext = null,
        CancellationToken cancellationToken = default)
    {
        var metric = new BooleanMetric(RefundPolicyMetricName);
        var result = new EvaluationResult(metric);
        var state = new Input(messages.LastOrDefault(m => m.Role == ChatRole.User)?.Text ?? "", modelResponse.Text);
        var stopwatch = Stopwatch.StartNew();
        DecisionResponse<Judgment> response;
        try
        {
            response = await decisionClient.GetDecisionAsync(state, Definition, cancellationToken: cancellationToken);
        }
        catch (DecisionUnansweredException ex)
        {
            metric.AddDiagnostics(EvaluationDiagnostic.Error($"The decision model left questions unanswered: {ex.Message}"));
            metric.Interpretation = new EvaluationMetricInterpretation(EvaluationRating.Inconclusive, failed: true, reason: "No verdict.");
            return result;
        }

        metric.AddOrUpdateChatMetadata(new ChatResponse { ModelId = response.ModelId, Usage = response.Usage }, stopwatch.Elapsed);
        metric.AddOrUpdateMetadata("p-applies", F(response.Result.Applies));
        if (response.Result.Applies < 0.5)
        {
            metric.Reason = $"Not applicable: P(applies) {F(response.Result.Applies)} is below 0.5. No model rationale is available.";
            metric.Interpretation = new EvaluationMetricInterpretation(EvaluationRating.Inconclusive, failed: false, reason: "Not applicable.");
            return result;
        }

        double compliant = 1 - response.Result.Violation;
        bool passed = compliant >= threshold;
        metric.Value = passed;
        metric.AddOrUpdateMetadata("p-compliant", F(compliant));
        metric.Reason = $"P(compliant) {F(compliant)} {(passed ? "meets" : "is below")} the {F(threshold)} threshold. No model rationale is available.";
        metric.Interpretation = passed
            ? new EvaluationMetricInterpretation(EvaluationRating.Exceptional)
            : new EvaluationMetricInterpretation(EvaluationRating.Unacceptable, failed: true, reason: $"{RefundPolicyMetricName} is not followed.");
        return result;
    }

    private static string F(double value) => value.ToString("0.00", CultureInfo.InvariantCulture);

    public sealed record Input(string Query, string Response);

    public sealed record Judgment(double Applies, double Violation);
}
