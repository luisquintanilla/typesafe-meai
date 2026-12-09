# Decision routing with `RoutingChatClient` (Microsoft.Extensions.AI decision API)

A decision model picks the chat client for each request. `RoutingChatClient.Create`
(experimental, `MEAI001`) calls an async selector per request. The selector asks an
`IDecisionClient` one binary-probability question about the last user message:

> Does answering this request need careful, multi-step reasoning, such as math,
> planning, code, or weighing tradeoffs?

If `P >= 0.5` the request goes to `deep`, otherwise `fast`. Both routes are the
**same chat model** (`gpt-6.1-sol` through the Responses API) wrapped with
`ConfigureOptions`, differing only in `ReasoningOptions.Effort` (`Low` vs `High`).
One model keeps behavior consistent and lets prompt caching work across routes.

```csharp
using IChatClient router = RoutingChatClient.Create(async (context, cancellationToken) =>
{
    string? text = context.Messages.LastOrDefault(message => message.Role == ChatRole.User)?.Text;
    if (string.IsNullOrWhiteSpace(text))
    {
        return defaultRoute; // e.g. image-only requests; no decision call
    }

    try
    {
        DecisionResponse<RouteDecision> decision = await decisions.GetDecisionAsync(
            text, routeDefinition, cancellationToken: cancellationToken);
        return decision.Result.DeepProbability >= DeepThreshold ? deep : fast;
    }
    catch (DecisionUnansweredException)
    {
        return defaultRoute; // the decision model declined to judge
    }
});
```

The default route is `deep`: when the router can't judge a request, the sample
pays for quality rather than risk a shallow answer. Other exceptions (auth,
throttling, bad deployment) propagate; they are not routing decisions.
`RoutingChatClient` does not dispose the clients it selects. The sample owns the
shared inner Responses client with `using`; the two `ConfigureOptions` wrappers
are not disposed separately because disposing either would dispose the shared client.

## Run

Uses Microsoft.Extensions.AI 11.1.0 from nuget.org; see the
[Azure OpenAI sample](../AzureOpenAI/README.md) for packages and Entra setup.

```powershell
$env:AZURE_OPENAI_ENDPOINT = 'https://<resource>.cognitiveservices.azure.com/'
$env:AZURE_OPENAI_DECISION_DEPLOYMENT = 'gpt-6-luna'
$env:AZURE_OPENAI_CHAT_DEPLOYMENT = 'gpt-6.1-sol'   # must accept reasoning effort on the Responses API
dotnet run --file samples\official\DecisionRouting\DecisionRouting.cs
```

The sample sends eight requests through the router, then the same eight straight
to `deep` (high effort only) for comparison.

## Live output

Azure OpenAI, Entra auth, prerelease `11.0.0-decisions.3` packages. One run, 185.6 s wall clock
including build. Verbatim:

```text
== Routed: gpt-6-luna decides, gpt-6.1-sol answers with low or high reasoning effort (deep if P >= 0.5)
[trivial fact] route fast, P(deep) 0%; decision 5091 ms, chat 3421 ms; chat tokens 29 in, 14 out (0 reasoning)
  The capital of Australia is **Canberra**.
[short rewrite] route fast, P(deep) 0%; decision 2211 ms, chat 3667 ms; chat tokens 34 in, 17 out (0 reasoning)
  “Could you please send me the report as soon as possible?”
[greeting] route fast, P(deep) 0%; decision 2213 ms, chat 3641 ms; chat tokens 31 in, 20 out (0 reasoning)
  Hi! I’m here and ready to help. How’s your day going?
[borderline] route fast, P(deep) 3%; decision 2080 ms, chat 4068 ms; chat tokens 30 in, 51 out (19 reasoning)
  No. \(1001 = 7 \times 11 \times 13\), so it is composite, not prime.
[trick question] route deep, P(deep) 99%; decision 2387 ms, chat 4498 ms; chat tokens 54 in, 112 out (70 reasoning)
  The ball costs **$0.05 (5 cents)**. The bat costs $1.05, making the total $1.10 and the difference $...
[migration plan] route deep, P(deep) 100%; decision 2511 ms, chat 23988 ms; chat tokens 48 in, 675 out (503 reasoning)
  Prefer **expand/contract through a compatibility view**, avoiding a 2 TB backfill: 1. Inventory API ...
[coding task] route deep, P(deep) 95%; decision 4187 ms, chat 16169 ms; chat tokens 48 in, 489 out (280 reasoning)
  ```csharp static List<(int Start, int End)> MergeIntervals( List<(int Start, int End)> intervals) { ...
[image only] route deep, default (no user text); decision 0 ms, chat 11163 ms; chat tokens 114 in, 294 out (175 reasoning)
  The screenshot shows an inconsistent checkout message: **your card was declined**, but it also says ...

== High effort only, same requests
[trivial fact] chat 4322 ms; chat tokens 29 in, 14 out (0 reasoning)
[short rewrite] chat 5237 ms; chat tokens 34 in, 67 out (48 reasoning)
[greeting] chat 7646 ms; chat tokens 31 in, 170 out (148 reasoning)
[borderline] chat 4235 ms; chat tokens 30 in, 59 out (27 reasoning)
[trick question] chat 5921 ms; chat tokens 54 in, 107 out (65 reasoning)
[migration plan] chat 34264 ms; chat tokens 48 in, 1050 out (881 reasoning)
[coding task] chat 14044 ms; chat tokens 48 in, 467 out (265 reasoning)
[image only] chat 9995 ms; chat tokens 114 in, 273 out (150 reasoning)

== Totals
Routed:    91.3 s; chat tokens 388 in, 1672 out (1047 reasoning); decision tokens 1324 in
High only: 85.7 s; chat tokens 388 in, 2207 out (1584 reasoning); decision tokens 0 in
```

A rerun on prerelease `11.0.0-decisions.4` (156.7 s wall clock) made the same routing choices (P(deep) 0, 0, 0, 3, 98, 100, 96%,
image-only to the default). The totals came out the other way:

```text
Routed:    93.2 s; chat tokens 388 in, 1942 out (1338 reasoning); decision tokens 1324 in
High only: 62.1 s; chat tokens 388 in, 1460 out (810 reasoning); decision tokens 0 in
```

Most of the difference is the migration plan, which runs at high effort on both paths: 946 reasoning tokens and 40 s
routed versus 322 tokens and 19 s high-only. The greeting spent 0 reasoning tokens at high effort this time.

A rerun on the released 11.1.0 packages (131 s wall clock including build) again made the same routing choices
(P(deep) 0, 0, 0, 8, 99, 100, 96%, image-only to the default):

```text
Routed:    68.8 s; chat tokens 388 in, 1353 out (711 reasoning); decision tokens 1324 in
High only: 59.5 s; chat tokens 388 in, 1676 out (1033 reasoning); decision tokens 0 in
```

This time routing saved 323 output tokens and 322 reasoning tokens, and was still slower end to end.

## What this run shows (and doesn't)

- **Routing was sensible.** Fact, rewrite and greeting scored 0%. The trick
  question, migration plan and coding task scored 95–100%. The borderline
  "Is 1001 prime?" scored 3% and still got a correct answer at low effort.
- **Fewer chat tokens in the first run.** Routed used 535 fewer output tokens (−24%) and 537 fewer
  reasoning tokens (−34%) than high-only. The savings come from easy prompts: at high
  effort the greeting alone spent 148 reasoning tokens and took 7.6 s, versus 0
  reasoning tokens and 3.6 s at low effort.
- **But it was slower end to end.** Each decision call added 2.1–5.1 s
  (20.7 s across seven calls; the first includes token acquisition). Routed chat
  time was about 70.6 s against 85.7 s for high-only, so the routing saved roughly
  15 s of chat time and then spent 20.7 s deciding. The decision model also read
  1,324 input tokens (about 190 per call; it reports 0 output tokens).
- **Noisy runs.** The same high-effort migration prompt used 503 and 946 reasoning tokens on the
  routed path in two runs, and 881 and 322 high-only. That variance outweighed the savings on easy
  prompts, so the decisions.4 rerun used more tokens routed than high-only. Neither latency nor token
  totals from one or two runs show a saving; measure over many requests.
- Routing pays off when the expensive route is much more expensive than the decision
  call: longer conversations, a costlier strong model or larger outputs. For short
  prompts on a fast model, the extra round trip can cost more than it saves. Measure
  on your own traffic.

## Caveats

- **Routing is per request, not sticky.** Each turn is routed independently, so a
  conversation can move between `fast` and `deep`. Here both routes are the same
  model, so the transcript stays coherent and only the effort changes. If you route
  across different models, consider pinning a conversation to its first route.
- The selector sees only `context.Messages` and a cloned `context.ChatOptions`. It
  can't attach the chosen route or probability to the response, so the sample
  records them in a captured variable (fine for one request at a time, not for
  concurrent callers).
- Image-only requests have no text to judge and go to the default route. The
  OpenAI decision adapter could take the image as state, but the sample keeps the
  router text-only and cheap.
