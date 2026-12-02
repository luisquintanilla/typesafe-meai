# Decision API behaviors (proposed Microsoft.Extensions.AI API)

This file-based app runs the proposed decision API from dotnet/extensions#7796, through the OpenAI adapter in
dotnet/extensions#7957, against an Azure OpenAI decision deployment. It covers the behaviors that the
[Azure OpenAI sample](../AzureOpenAI/README.md) does not:

- local argument checks: content passed as typed state, `AsAIFunction` with an `AIContent` `TState`, and selecting a
  `[JsonIgnore]` property;
- `ModelId`, `Usage`, `Answers`, `RawRepresentation` and `GetChoiceDistribution` on `DecisionResponse<TResult>`;
- JSON-null state, both with an image and on its own;
- partial answers from the untyped `GetDecisionAsync`, read with pattern matching (`response.GetAnswer("category") is
  ChoiceDecisionAnswer choice`, then `DecisionEnumDefinition<T>.Parse`), compared with the typed path's
  `DecisionUnansweredException`;
- a provider error that propagates as the OpenAI SDK's `ClientResultException`;
- decision tools with `FunctionInvokingChatClient`: `AsAIFunction` with its default `EvaluateDecision` name, two
  decision tools with distinct names, and the untyped `AIFunctionFactory.Create` partial-answer tool;
- whether chat models keep the `state` wrapper that `AsAIFunction` declares.

The probe questions in the partial-answer scenarios ask about sensitive attributes, so the service may refuse them.
Each run reports which questions went unanswered. Nothing is simulated.

## Run

Build the packages first, as described in the [Azure OpenAI sample](../AzureOpenAI/README.md#build-the-packages).
Then sign in with an identity that has access to the resource, and run:

```powershell
$env:AZURE_OPENAI_ENDPOINT = "https://<resource>.cognitiveservices.azure.com/"
$env:AZURE_OPENAI_DECISION_DEPLOYMENT = "<decision deployment, such as gpt-6-luna>"
$env:AZURE_OPENAI_CHAT_DEPLOYMENT = "<chat deployment for the tool scenarios>"  # optional
dotnet run --file samples\official\DecisionBehaviors\DecisionBehaviors.cs
```

`--local` runs only the argument checks, with no service call. `--tool-arguments` runs the argument checks, the tool
scenarios and the [tool argument shape](#tool-argument-shape) probe. If `AZURE_OPENAI_CHAT_DEPLOYMENT` is not set, the tool
scenarios are skipped. They use the Responses API (`GetResponsesClient().AsIChatClient`) because Azure OpenAI
rejects function tools for reasoning models on `/chat/completions`.

## Example output

This run used `gpt-6-luna` for decisions and `gpt-6.1-sol` for chat, with dotnet/extensions#7796 at `4e9820de2c`
(tool scenarios rerun at `9b1993e762`) and dotnet/extensions#7957 at `3bbb83549b`. Long tool arguments and schemas
are trimmed here.

```text
== Local argument checks
  TextContent as typed state: ArgumentException (state)
  AIContent[] as typed state: ArgumentException (state)
  TextContent typed as object state: ArgumentException (state)
  AsAIFunction<TextContent>: ArgumentException (TState)
  AsAIFunction<IEnumerable<AIContent>>: ArgumentException (TState)
  AsAIFunction<object> invoked with TextContent: ArgumentException (state)
  Selecting a [JsonIgnore] property: ArgumentException (selector)

== Typed response metadata and GetChoiceDistribution
Category: Billing (Billing 100.0%, Technical 0.0%, Account 0.0%)
Refund probability: 100.0%; expected urgency (0=low, 2=high): 1.43
ModelId: gpt-6-luna; latency 3122 ms; tokens 444 in, 0 out, 444 total
Answers: category:Choice, refundProbability:Binary, urgency:Score
RawRepresentation: OpenAI.Decisions.DecisionResource; AdditionalProperties: (none)

== Null string state plus an image
Category: Billing (Billing 100.0%, Technical 0.0%, Account 0.0%)
Refund probability: 1.0%; expected urgency (0=low, 2=high): 1.99
Latency 2178 ms; tokens 485 in, 0 out, 485 total

== JsonElement null state only
DecisionUnansweredException: [category]
  category: unanswered (refusal)
  refundProbability: true 0.0%
  urgency: score 0.17

== Untyped GetDecisionAsync with pattern-matched partial answers
  category: billing
  probe0: unanswered (refusal)
  probe1: unanswered (refusal)
  probe2: true 50.0%
Pattern-matched: category Billing; unanswered [probe0, probe1]; latency 2256 ms

== Typed GetDecisionAsync with the same probes
DecisionUnansweredException: [probe0, probe1, probe2]; answered 1 of 4

== Provider error for an unknown deployment
System.ClientModel.ClientResultException: HTTP 404 (: DeploymentNotFound)
  body: {"error":{"code":"DeploymentNotFound","message":"The API deployment for this resource does not exist. ..."}}

== AsAIFunction with the default name
Name: EvaluateDecision; schema: {"type":"object","properties":{"state":{"description":"The application state for the declared decision.","type":"object","properties":{"id":{"type":"string"},"text":{"type":"string"}},"required":["id","text"]}},"required":["state"]}
  call EvaluateDecision({"state":{"id":"T-2001","text":"I was charged twice ..."}})
  result {"category":"Billing","refundProbability":1,"urgency":1.27}
  1 tool call(s); model gpt-6.1-sol; latency 10403 ms; tokens 332 in, 70 out, 402 total

== Two decision tools with distinct names
  call TriageTicket({"state":{...}})
  call AssessEscalation({"state":{...}})
  result {"category":"Billing","refundProbability":1,"urgency":1.4300000000000002}
  result {"managerProbability":0.9,"channel":"Email"}
  2 tool call(s); model gpt-6.1-sol; latency 12560 ms; tokens 522 in, 173 out, 695 total

== Untyped partial-answer tool from AIFunctionFactory.Create
Name: TriageTicket; schema: {"type":"object","properties":{"ticket":{"type":"object",...}},"required":["ticket"]}
  result {"refundProbability":1,"unanswered":[]}
  1 tool call(s); model gpt-6.1-sol; latency 11920 ms; tokens 277 in, 74 out, 351 total
```

The tool scenarios above were rerun with dotnet/extensions#7796 at `9b1993e762`, which emits a non-nullable `state`
schema. At `4e9820de2c`, `state` was `["object","null"]` and its strings were `["string","null"]`.

Refusals vary between runs. In an earlier run all three probes were refused. Here the service answered `probe2`,
so the typed path still threw for the whole request while the untyped call returned the partial result. Decision calls report
0 output tokens.

## Tool argument shape

`AsAIFunction` declares one `state` parameter that wraps `TState`. Some small models drop that wrapper and send
`TState`'s properties at the top level, which fails the required `state` argument. `--tool-arguments` checks this
with a raw Responses client, with no function invocation, a plain system prompt, and no hint about the wrapper. It
sends five tickets to each deployment in `AZURE_OPENAI_TOOL_PROBE_DEPLOYMENTS`; the last ticket has no ID.

```powershell
$env:AZURE_OPENAI_TOOL_PROBE_DEPLOYMENTS = "gpt-6.1-sol,gpt-6-luna"
$env:AZURE_OPENAI_TOOL_PROBE_REQUIRE = "1"  # optional: require a tool call
dotnet run --file samples\official\DecisionBehaviors\DecisionBehaviors.cs -- --tool-arguments
```

Two runs at `9b1993e762`, one with automatic tool choice and one with a required tool call:

| Deployment | Tool mode | Wrapped | Flattened | No call | Null fields | ID sent for the ticket without one |
| --- | --- | --- | --- | --- | --- | --- |
| gpt-6.1-sol | auto | 4/5 | 0 | 1 | 0 | none (asked for details instead) |
| gpt-6.1-sol | required | 5/5 | 0 | 0 | 0 | `""` |
| gpt-6-luna | auto | 5/5 | 0 | 0 | 0 | `""` |
| gpt-6-luna | required | 5/5 | 0 | 0 | 0 | `"unknown"` |

Neither model flattened the arguments or sent a null field. Both filled a missing required string with a
placeholder, which then reaches the decision as state. `gpt-6.1-sol` also often rewrote `text` and added its
own triage notes, for example `"... Triage: billing issue—duplicate charge/refund request; prioritize ..."`, so the
decision model can see the chat model's conclusions rather than only the customer's words.
