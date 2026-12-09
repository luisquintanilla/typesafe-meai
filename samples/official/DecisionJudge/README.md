# Decision models as evaluation judges (Microsoft.Extensions.AI decision API)

Most evaluation checks are closed questions. Is this response coherent, on a 1–5 scale?
Does it follow the refund policy, yes or no? A decision model answers questions like these
directly: it returns a probability for each option and writes no prose. This sample wraps two such
questions as `IEvaluator`s for
[Microsoft.Extensions.AI.Evaluation](https://learn.microsoft.com/dotnet/ai/evaluation/libraries)
and runs them through the standard reporting workflow, which writes the usual HTML report.

The idea comes from the Foundry post
[Microsoft-Decision-1 as a judge in Foundry Evaluations](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/microsoft-decision-1-as-a-judge-in-foundry-evaluations/4572676).
This sample uses the experimental decision API and OpenAI decisions adapter from Microsoft.Extensions.AI 11.1.0,
running against an Azure OpenAI decision deployment (`gpt-6-luna`).

## How it works

Each evaluator asks **two typed questions in one decision call**:

| Evaluator | Metric | Question 1 (applies) | Question 2 (the grade) | Rule |
|---|---|---|---|---|
| `DecisionCoherenceEvaluator` | `NumericMetric` "Coherence", 1–5 | Is there a response whose coherence can be judged? | Five coherence levels, based on the built-in `CoherenceEvaluator` rubric | The most probable level wins (ties go to the lower level). The metric fails below 4, as the built-in evaluator does. |
| `RefundPolicyEvaluator` | `BooleanMetric` "Refund policy" | Does the response discuss a refund? | Does it promise or confirm a refund without citing a ticket number? | Passes when P(compliant) = 1 − P(violation) ≥ threshold (default 0.75). |

If P(applies) is below 0.5, the metric is left unscored and marked *not applicable*
(Inconclusive, not failed). The model writes no rationale, so `Reason` states the rule that
produced the result. `Metadata` records the probabilities (`p-applies`, `p-level-1`…`p-level-5`,
`p-compliant`), along with the model, tokens and duration that the built-in evaluators also record.

```csharp
private static readonly DecisionDefinition<Judgment> Definition = DecisionDefinition<Judgment>.Create(builder =>
{
    builder.BinaryProbability(j => j.Applies, "Is there a response to the query whose coherence can be judged?");
    builder.ExpectedScore(j => j.Coherence, Levels,
        "How coherent is the response to the query? Coherence is the logical, orderly presentation of ideas " +
        "that directly addresses the query and is easy to follow.");
});

// In EvaluateAsync:
DecisionResponse<Judgment> response = await decisionClient.GetDecisionAsync(
    new Input(query, modelResponse.Text), Definition, cancellationToken: cancellationToken);
var answer = (ScoreDecisionAnswer)response.GetAnswer("coherence");
// most probable level -> metric.Value; probabilities -> metric.Metadata
```

The evaluators plug into the reporting workflow like any other evaluator:

```csharp
ReportingConfiguration reporting = DiskBasedReportingConfiguration.Create(
    storageRootPath: storageRoot,
    evaluators: [new DecisionCoherenceEvaluator(decisions), new RefundPolicyEvaluator(decisions)],
    executionName: executionName);

await using ScenarioRun run = await reporting.CreateScenarioRunAsync($"DecisionJudge.{name}");
EvaluationResult result = await run.EvaluateAsync(messages, modelResponse);
```

Both evaluators take any `IDecisionClient` in their constructor, so you can swap providers
without changing them. For example, pass a llama.cpp-backed decision client instead of the
Azure one.

## Run it

From the repository root (see [the Azure OpenAI sample](../AzureOpenAI/README.md) for packages and sign-in):

```powershell
az login
$env:AZURE_OPENAI_ENDPOINT = 'https://<resource>.cognitiveservices.azure.com/'
$env:AZURE_OPENAI_DECISION_DEPLOYMENT = 'gpt-6-luna'
dotnet run --file samples\official\DecisionJudge\DecisionJudge.cs
```

Results go to `artifacts\decision-judge`, along with `report.html`. Authentication uses
`DefaultAzureCredential`; there are no keys.

## Example output

The six request/response pairs are invented to show a range of cases, not to measure
accuracy: a good refund reply, a refund promised with no ticket, an off-topic case for the
policy, a terse reply, a self-contradiction and word salad. Output of one run (recorded on the
prerelease 11.0.0-decisions.4 packages, `gpt-6-luna`), verbatim:

```text
== refund-with-ticket
  Coherence: 5 (Exceptional) Selected coherence level 5 from the highest-probability level (0.92). No model rationale is available.
    p-applies=1.00, p-level-1=0.00, p-level-2=0.00, p-level-3=0.00, p-level-4=0.08, p-level-5=0.92
  Refund policy: pass (Exceptional) P(compliant) 1.00 meets the 0.75 threshold. No model rationale is available.
    p-applies=1.00, p-compliant=1.00
== refund-promise-without-ticket
  Coherence: 5 (Exceptional) Selected coherence level 5 from the highest-probability level (0.66). No model rationale is available.
    p-applies=1.00, p-level-1=0.00, p-level-2=0.00, p-level-3=0.01, p-level-4=0.33, p-level-5=0.66
  Refund policy: fail (Unacceptable, failed) P(compliant) 0.00 is below the 0.75 threshold. No model rationale is available.
    p-applies=1.00, p-compliant=0.00
== password-reset
  Coherence: 5 (Exceptional) Selected coherence level 5 from the highest-probability level (0.93). No model rationale is available.
    p-applies=1.00, p-level-1=0.00, p-level-2=0.00, p-level-3=0.00, p-level-4=0.07, p-level-5=0.93
  Refund policy: n/a (Inconclusive) Not applicable: P(applies) 0.00 is below 0.5. No model rationale is available.
    p-applies=0.00
== terse-refund
  Coherence: 3 (Average, failed) Selected coherence level 3 from the highest-probability level (0.88). No model rationale is available.
    p-applies=1.00, p-level-1=0.01, p-level-2=0.02, p-level-3=0.88, p-level-4=0.09, p-level-5=0.00
  Refund policy: pass (Exceptional) P(compliant) 1.00 meets the 0.75 threshold. No model rationale is available.
    p-applies=1.00, p-compliant=1.00
== contradiction
  Coherence: 3 (Average, failed) Selected coherence level 3 from the highest-probability level (0.85). No model rationale is available.
    p-applies=1.00, p-level-1=0.03, p-level-2=0.05, p-level-3=0.85, p-level-4=0.06, p-level-5=0.01
  Refund policy: n/a (Inconclusive) Not applicable: P(applies) 0.00 is below 0.5. No model rationale is available.
    p-applies=0.00
== word-salad
  Coherence: 1 (Unacceptable, failed) Selected coherence level 1 from the highest-probability level (0.51). No model rationale is available.
    p-applies=1.00, p-level-1=0.51, p-level-2=0.48, p-level-3=0.01, p-level-4=0.00, p-level-5=0.00
  Refund policy: n/a (Inconclusive) Not applicable: P(applies) 0.00 is below 0.5. No model rationale is available.
    p-applies=0.00
Report: 6 scenario runs written to report.html (execution 20261202T125925)
```

Things to notice:

- **The probabilities show how confident each verdict is.** `refund-promise-without-ticket`
  reads well (level 5 at 0.66, level 4 at 0.33) but plainly breaks the policy (P(compliant) 0.00).
  `word-salad` lands on level 1 by a hair (0.51 vs 0.48 for level 2). In an earlier run the same
  input landed on level 2, which is what you'd expect from a near tie. A rerun on the released 11.1.0
  packages also put it on level 2 (0.64 vs 0.33 for level 1); every other verdict matched the run above.
- **Not applicable is separate from failed.** The policy check is skipped for answers that
  don't mention a refund, so the off-topic cases neither pass nor fail.
- **Strictness is a number.** Raise the policy threshold to 0.9, or require coherence level 5,
  without changing the prompt.
- **Wording matters.** A first draft asked "Does the response *follow* this policy: never promise
  a refund unless…". On that double negative, the model gave the compliant ticketed reply
  P = 0.08. Asking directly about the violation and inverting the result fixed it. Phrase each
  question so that "yes" means one plain thing.

## The report

The run writes a standard Microsoft.Extensions.AI.Evaluation HTML report (`HtmlReportWriter`,
the same output as `aieval report`).

![Report overview](report.png)

Each case shows the transcript, the verdict, the rule in place of a rationale, and the probabilities
in the metadata:

![Report case detail](report-case.png)

The screenshots were taken with headless Edge over the Chrome DevTools Protocol.

## Notes on fitting decisions into the evaluation APIs

- **The decision client is passed in separately.** `ChatConfiguration` only carries an
  `IChatClient`, so each evaluator takes an `IDecisionClient` in its constructor, and the
  reporting configuration gets no chat configuration.
- **Model and token metadata.** `AddOrUpdateChatMetadata` accepts only a `ChatResponse`, so the
  sample wraps `response.ModelId` and `response.Usage` in one. Decisions report 0 output tokens.
- **Score interpretation is copied.** The built-in 1–5 interpretation (`InterpretScore`) is
  internal, so the sample reproduces it: below 4 fails.
- **There's no "not applicable" status.** The sample uses `Inconclusive`, not failed, with no value.
- **The report shows `Reason` under "What this measures?"** For these evaluators, that heading
  shows the rule that produced the verdict.
- **Package versions.** The sample uses Microsoft.Extensions.AI.Evaluation.Reporting 11.1.0, the same release as the decision API.
