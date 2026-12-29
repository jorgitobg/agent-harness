# agent-harness

A readable agent harness built from scratch in Python: typed tools, guardrails, a budgeted
agent loop, context compaction, memory, sub-agents, hooks, a model router, tracing and evals.

[![CI](https://github.com/jorgitobg/agent-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/jorgitobg/agent-harness/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-Apache--2.0-blue)

## Why this exists

Tools like Claude Code, Codex or Hermes all run on the same machinery: a tool registry, a
model loop with limits, context management, permission checks and tracing. Frameworks
hide those parts. This repository builds them one at a time, small enough to read in one
sitting, so that every design decision can be seen, tested and argued about.

## Status

Early and built in the open, one user story per pull request.

| Story | What | State |
|---|---|---|
| US1 | Typed tool registry with JSON Schema validation | ✅ done |
| US2 | Permission levels, allow/deny lists, human confirmation | ✅ done, including `CliConfirmation`: a terminal prompt that fails closed (only `y`/`yes` approves; empty, noise, EOF or Ctrl-C refuse). The operator approves only what is shown in full: a tool name over 64 characters or arguments over 200 characters (after escaping) are refused without a prompt, and control characters, newlines and escape sequences are displayed as `\x..`/`\u....` escapes. Limits: no paging or spill of long arguments (nothing is written to disk), so a legitimately long call is refused rather than reviewed, and display escaping covers what Python treats as non-printable |
| US3 | Agent loop with step / token / cost / time budgets, typed stop reasons | ✅ done |
| US4 | Context compaction (token estimator, keep task + last N, summary via model port) | ✅ done |
| US5 | Pre/post tool hooks (block, rewrite args, redact output; fail closed) | ✅ done (wired into the demo: secret redaction) |
| US6 | Sub-agents: a tool that runs a child loop with its own transcript and budget; only the final answer returns | ✅ done (`--subagent` demo). Child spend is charged to the parent budget through a shared `UsageLedger` (tokens and cost can stop the parent with `max_tokens`/`max_cost`) |
| US7 | Model router with fallback (cloud ↔ local OpenAI-compatible) | ✅ router done (rule-based: failed tool or long transcript → strong tier; fallback on error; wired into `--router` demo). Not done: cost/latency-aware routing, real-model evaluation of the heuristic |
| US8 | Tracing, replay and evals | ✅ tracing and replay done (`--trace` demo). ✅ eval runner over scripted models (`python -m agent_harness.evals`, results in [`evals/`](evals/results.md)). ✅ `CostEstimator` estimates only when cost is absent; reported zero is preserved (caller-supplied prices; estimate, not invoice). Unknown cost is `None` and remains unknown in accumulated usage unless a caller explicitly estimates it; cost budgets can only stop on known spend. Not done: evals over real models |

**Evals.** `python -m agent_harness.evals` runs a fixed set of four tasks (lookup, save, denied write, runaway loop) against two scripted candidates, one careful and one sloppy, and scores each run with code: tool calls made, note stored, stop reason. The denied-write task passes only if the model actually requested the intended write, the guard returned an explicit `denied` result for that call (a validation or unknown-tool error does not count), the note state is unchanged and the run ends with a final answer; a model that never tries, errors out or hits a budget fails. `--write` regenerates `evals/results.md` and `evals/results.json`; a test fails if the committed files drift from a fresh run. The candidates are scripted turn lists, so the table measures the harness and its scorers, not any real model. A real model plugs in through the same `ModelClient` port.

Full spec with acceptance criteria: [docs/spec/0001-agent-harness.md](docs/spec/0001-agent-harness.md).

## Architecture

```mermaid
flowchart LR
  subgraph domain [domain - pure]
    T[ToolSpec / ToolCall / ToolResult]
  end
  subgraph application [application - use cases]
    R[ToolRegistry] --> T
  end
  subgraph adapters [adapters - edge]
    M[Model clients]
    C[Confirmation UI]
  end
  M -. ports .-> application
  C -. ports .-> application
```

Dependencies point inward only. The domain has no I/O; adapters translate to provider formats.

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev,mcp]'   # drop mcp to skip the MCP adapter and its tests
pytest
```

```python
from agent_harness.application.registry import ToolRegistry
from agent_harness.domain.tools import ToolCall, ToolSpec

registry = ToolRegistry()
registry.register(
    ToolSpec(
        "add",
        "Add two integers.",
        {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        },
    ),
    lambda args: args["a"] + args["b"],
)

registry.dispatch(ToolCall("c1", "add", {"a": 2, "b": 3})).for_model()
# {'ok': True, 'output': 5}
registry.dispatch(ToolCall("c2", "add", {"a": "two"})).for_model()
# {'ok': False, 'error': 'invalid_arguments', 'message': ..., 'issues': [...]}
```

Model mistakes never raise: they come back as structured results the model can read and fix.

### Against a real model (OpenAI-compatible endpoint)

`OpenAICompatModel` implements the model port for any chat-completions endpoint with tool calling (hosted services, OpenRouter, llama.cpp, Ollama). Standard library only; https is required except for `localhost`.

```bash
AGENT_HARNESS_API_KEY=... python -m agent_harness.live \
  --base-url https://openrouter.ai/api/v1 --model <model-name> \
  "Search my notes for the word 'story' and tell me the title of the matching note."
```

The key comes from the environment only. The example agent can read notes but has no operator attached, so its writes are refused.

How it was checked, and what that does and does not show:
- The test suite never touches the network. The contract tests replay a **conversation recorded from a real run** (a free-tier model on OpenRouter, 2026-11-05: the model asked for `search_notes`, the harness returned the result, the model answered). The tests assert that the requests the adapter builds are identical to the ones the real service accepted. The fixture holds no headers or credentials.
- The same command was run live against that model and answered correctly in 2 steps. With `--max-tokens 40` the model spent its whole budget on hidden reasoning and returned nothing; the adapter reports that as a typed `model_error` stop (`token budget exhausted`) and the key never appears in output.
- One free model on one day is an anecdote, not a benchmark. Another free model returned `429` (rate limited) in the same session, which is reported the same typed way. Error messages carry a status code or a short reason, never request or response bodies.

### MCP tools (optional)

`pip install 'agent-harness[mcp]'` (from a checkout: `pip install -e '.[mcp]'`) adds a stdio client that registers a server's tools. The core still depends only on `jsonschema`.

```python
with McpStdioClient("my-server", ["--flag"], env={"SERVER_TOKEN": token}) as mcp:
    registry = ToolRegistry()
    mcp.register_tools(registry, levels={"search": PermissionLevel.READ}, prefix="docs_")
    guarded = GuardedRegistry(registry, PermissionPolicy(), CliConfirmation())
    AgentLoop(model, registry, dispatcher=guarded).run("...")
```

`python -m agent_harness.mcp_demo` runs this offline against a small bundled server.

The server is treated as untrusted. Tools you do not list are `WRITE` (ask), whatever the server's annotations say. Its environment is the SDK's short default list (`HOME`, `PATH`, ...) plus your `env`, so secrets are not inherited. A name collision, unusable name, or a `$ref` that is not a plain local pointer to a schema (or that loops without descending) registers nothing. Server errors, timeouts and schemas that break validation come back as failed `ToolResult`s.

Known limits: processes the server itself spawns can survive `close`, and neither schema text nor tool count is capped.

Limits: tools only (no resources, prompts or HTTP); non-text content is replaced by a placeholder. Output is truncated (20,000 characters by default) after the SDK has read the whole message, so this bounds the transcript, not memory. The environment filter is not a sandbox: the server runs with your user's file and network access. Server stderr goes to yours unfiltered. Schema regexes are not checked for pathological backtracking. No automatic restart, and the tool list is read once.

### Offline demo (no keys, no network)

```bash
python -m agent_harness.demo          # operator approves the write
python -m agent_harness.demo --deny   # operator refuses the write
python -m agent_harness.demo --router # cheap tier down, router falls back
python -m agent_harness.demo --subagent # parent delegates to an isolated child loop
python -m agent_harness.demo --trace  # record spans, then replay the run with no model
```

Real loop, registry, guardrails and budgets, driven by a scripted model with two in-memory
tools: `search_notes` (read, allowed) and `write_note` (write, asks the operator first).
Output of the three runs, pasted verbatim from the commands above (`--router` puts a cheap
tier that is down in front of the scripted model; the US7 router falls back to the strong tier):

```text
$ python -m agent_harness.demo
operator answer to confirmations: yes
  tool search_notes: ok -> ['todo']
  tool read_note: ok -> Staging login uses token [REDACTED] (fake, for the redaction demo).
  tool write_note: ok -> saved note 'plan'
confirmations asked: [('write_note', 'write')]
stop_reason=final_answer steps=4
final_answer="Done: the plan is saved as note 'plan'."
notes now: ['deploy', 'plan', 'todo', 'welcome']

$ python -m agent_harness.demo --deny
operator answer to confirmations: no
  tool search_notes: ok -> ['todo']
  tool read_note: ok -> Staging login uses token [REDACTED] (fake, for the redaction demo).
  tool write_note: refused/failed (denied) -> operator refused tool 'write_note'
confirmations asked: [('write_note', 'write')]
stop_reason=final_answer steps=4
final_answer='The operator refused the write, so the plan was not saved.'
notes now: ['deploy', 'todo', 'welcome']

$ python -m agent_harness.demo --router
operator answer to confirmations: yes
  tool search_notes: ok -> ['todo']
  tool read_note: ok -> Staging login uses token [REDACTED] (fake, for the redaction demo).
  tool write_note: ok -> saved note 'plan'
confirmations asked: [('write_note', 'write')]
stop_reason=final_answer steps=4
final_answer="Done: the plan is saved as note 'plan'."
notes now: ['deploy', 'plan', 'todo', 'welcome']
model routes: ['cheap->strong', 'cheap->strong', 'cheap->strong', 'cheap->strong']
```

```text
$ python -m agent_harness.demo --subagent
parent transcript: 4 messages, tool calls: ['delegate_reading']
  parent got: The deploy note says staging uses a (redacted) token.
child transcript: 4 messages, steps=2, tokens=205
parent stop_reason=final_answer steps=2 tokens=330 (own 125 + child 205)
```

The parent transcript holds one tool result (the child's final answer); the child's `read_note` call and redaction stay inside the child's own 4-message transcript.  Its 205 tokens are charged to the parent through the shared ledger (total 330), so a sub-agent cannot spend outside the parent budget.

Note the closing line of the `--deny` run: the scripted model does not read tool results, so the
demo scripts a different final answer for the refused case (it says the plan was not saved)
rather than letting it claim success. The guard did its job either way (`notes now` has no
`plan`). A real model would read the `denied` result and react; the harness does not rely on the
model to enforce policy.

```text
$ python -m agent_harness.demo --trace
span  1 model scripted       latency=50ms tokens=150 cost=$0.0000
span  2 tool  search_notes   latency=50ms tokens=0 cost=$0.0000
span  3 model scripted       latency=50ms tokens=150 cost=$0.0000
span  4 tool  read_note      latency=50ms tokens=0 cost=$0.0000
span  5 model scripted       latency=50ms tokens=150 cost=$0.0000
span  6 tool  write_note     latency=50ms tokens=0 cost=$0.0000
span  7 model scripted       latency=50ms tokens=150 cost=$0.0000
trace: 7 spans, tokens=600, cost=$0.0000
replay: stop_reason=final_answer steps=4
replay identical to original (transcript and usage): True
```

Every model and tool call becomes a span (name, latency, tokens, reported cost). The demo uses a fake clock, so latency is a fixed 50 ms per call and cost is $0 because the scripted model reports none; with a real adapter these come from the clock and the provider's usage. The trace is serialised to JSON lines and replayed by `ReplayModel` + `ReplayDispatcher` with no model and no tools registered; the replayed transcript and usage are compared with the original. Replay reproduces what was recorded, it does not re-evaluate a changed prompt.

Traces recorded before unknown costs became `None` stored a missing or malformed provider cost as `0.0`. That number is indistinguishable from a genuinely reported zero when the file is read back, so old traces are read as known-free spend; the fix applies to new runs only, and rewriting recorded traces would falsify evidence.

## Design decisions

- [ADR 0001](docs/adr/0001-hexagonal-core-without-agent-framework.md) — hexagonal core, no agent framework: more code, but every concept is visible and testable.
- [ADR 0002](docs/adr/0002-json-schema-for-tool-arguments.md) — JSON Schema as the tool contract: the same schema goes to the model, to validation and to MCP.

## How this is built

Spec first, then one pull request per story, each with tests, strict typing (pyright strict),
ruff and secret scanning in CI. AI-assisted, human-reviewed.

## License

Apache-2.0
