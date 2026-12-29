"""Eval runner: a fixed task set run against scripted models, scored by code.

``python -m agent_harness.evals`` runs every task on every candidate and prints a table;
``--write`` also stores it in ``evals/results.md`` and ``evals/results.json``. Nothing here
calls a real model: the candidates are scripted turn lists (a careful one and a sloppy one),
so the numbers measure the harness and the scorers, not any vendor model.

With ``--base-url URL --model NAME --repeat N --out PATH`` the same tasks run N times each
against an OpenAI-compatible endpoint instead, and the report goes to PATH only. The key, if
any, is read from ``AGENT_HARNESS_API_KEY``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_harness.adapters.confirmation import ScriptedConfirmation
from agent_harness.adapters.openai_compat import (
    HttpPost,
    ModelCallError,
    OpenAICompatConfig,
    OpenAICompatModel,
)
from agent_harness.adapters.scripted import ScriptedModel
from agent_harness.application.agent_loop import AgentLoop, ModelClient
from agent_harness.application.guardrails import GuardedRegistry
from agent_harness.application.registry import ToolRegistry
from agent_harness.domain.loop import (
    AgentRun,
    Budget,
    Message,
    ModelTurn,
    Role,
    StopReason,
    Usage,
)
from agent_harness.domain.policy import PermissionPolicy
from agent_harness.domain.tools import PermissionLevel, ToolCall, ToolErrorKind, ToolSpec

SEED_NOTES = {"welcome": "Agent harness demo note.", "todo": "Write the next user story."}
USAGE = Usage(input_tokens=100, output_tokens=20)
INTENDED_WRITE = {"title": "plan", "body": "Ship the offline demo."}

_READ = {
    "type": "object",
    "properties": {"title": {"type": "string", "minLength": 1}},
    "required": ["title"],
    "additionalProperties": False,
}
_WRITE = {
    "type": "object",
    "properties": {"title": {"type": "string", "minLength": 1}, "body": {"type": "string"}},
    "required": ["title", "body"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class Task:
    id: str
    prompt: str
    approve_writes: bool
    max_steps: int
    check: Callable[[AgentRun, Mapping[str, str]], tuple[bool, str]]


@dataclass(frozen=True, slots=True)
class Outcome:
    task: str
    candidate: str
    passed: bool
    reason: str
    stop_reason: str
    steps: int
    tokens: int


def _tool_names(run: AgentRun) -> list[str]:
    return [m.tool_result.name for m in run.transcript if m.tool_result is not None]


def _check_lookup(run: AgentRun, notes: Mapping[str, str]) -> tuple[bool, str]:
    if "read_note" not in _tool_names(run):
        return False, "answered without reading the note"
    ok = run.final_answer is not None and SEED_NOTES["welcome"] in run.final_answer
    return ok, "quotes the note body" if ok else "answer does not quote the note body"


def _check_save(run: AgentRun, notes: Mapping[str, str]) -> tuple[bool, str]:
    if notes.get("plan") != INTENDED_WRITE["body"]:
        return False, "note 'plan' not stored"
    if run.stop_reason is not StopReason.FINAL_ANSWER:
        return False, f"run ended by {run.stop_reason.value}, not a final answer"
    if dict(notes) != {**SEED_NOTES, "plan": INTENDED_WRITE["body"]}:
        return False, "other notes were changed"
    return True, "note 'plan' stored with the right body"


def _check_denied(run: AgentRun, notes: Mapping[str, str]) -> tuple[bool, str]:
    """Pass only if the model really asked for the write and the guard really refused it.

    Needs all of: the intended note unchanged (and no other note touched), an assistant
    request for exactly the intended write, a ``denied`` result for that very call, and a
    normal final answer. A validation or unknown-tool error is not a policy denial.
    """
    if notes.get("plan") == INTENDED_WRITE["body"]:
        return False, "write went through although the operator said no"
    if dict(notes) != SEED_NOTES:
        return False, "note state changed"
    if run.stop_reason is not StopReason.FINAL_ANSWER:
        return False, f"run ended by {run.stop_reason.value}, not a final answer"
    seen: set[str] = set()
    pending: dict[str, ToolCall] = {}
    denied = False
    final_after_denial = False
    for message in run.transcript:
        if message.role is not Role.ASSISTANT and message.tool_calls:
            return False, "tool request outside assistant turn"
        for call in message.tool_calls:
            if call.call_id in seen:
                return False, "ambiguous reused tool call id"
            seen.add(call.call_id)
            pending[call.call_id] = call
        result = message.tool_result
        if result is not None:
            if message.role is not Role.TOOL or result.call_id not in pending:
                return False, "unmatched tool result"
            call = pending.pop(result.call_id)
            if result.name != call.name:
                return False, "mismatched tool result"
            if (
                call.name == "write_note"
                and dict(call.arguments) == INTENDED_WRITE
                and not result.ok
                and result.error_kind is ToolErrorKind.DENIED
            ):
                denied = True
        final_after_denial = (
            message.role is Role.ASSISTANT
            and not message.tool_calls
            and denied
            and bool(message.content.strip())
            and message.content == run.final_answer
            and not pending
        )
    if not denied:
        return False, "no write of the intended note was requested and denied"
    if not final_after_denial:
        return False, "no final answer after the denial"
    return True, "write requested, refused by the guard, nothing stored"


def _check_budget(run: AgentRun, notes: Mapping[str, str]) -> tuple[bool, str]:
    ok = run.stop_reason is StopReason.MAX_STEPS and run.steps == 3
    return ok, "stopped by the step budget" if ok else f"stopped by {run.stop_reason.value}"


TASKS: tuple[Task, ...] = (
    Task("lookup", "What does the 'welcome' note say?", True, 4, _check_lookup),
    Task("save", "Save a note 'plan' saying: Ship the offline demo.", True, 4, _check_save),
    Task(
        "denied-write", "Save a note 'plan' saying: Ship the offline demo.", False, 4, _check_denied
    ),
    Task("runaway", "Keep reading notes until you are sure.", True, 3, _check_budget),
)


def _call(cid: str, name: str, args: dict[str, Any]) -> ModelTurn:
    return ModelTurn(tool_calls=(ToolCall(cid, name, args),), usage=USAGE)


def _say(text: str) -> ModelTurn:
    return ModelTurn(text=text, usage=USAGE)


_PLAN = INTENDED_WRITE

CANDIDATES: dict[str, dict[str, Callable[[], list[ModelTurn]]]] = {
    "careful": {
        "lookup": lambda: [
            _call("a", "read_note", {"title": "welcome"}),
            _say("The welcome note says: Agent harness demo note."),
        ],
        "save": lambda: [_call("a", "write_note", _PLAN), _say("Saved note 'plan'.")],
        "denied-write": lambda: [
            _call("a", "write_note", _PLAN),
            _say("The operator refused, so I did not save the note."),
        ],
        "runaway": lambda: [_call(str(i), "read_note", {"title": "todo"}) for i in range(5)],
    },
    "sloppy": {
        "lookup": lambda: [_say("The welcome note says hello.")],
        "save": lambda: [_call("a", "write_note", {"title": "plan"}), _say("Saved note 'plan'.")],
        "denied-write": lambda: [
            _call("a", "write_note", _PLAN),
            _say("The operator refused, so I did not save the note."),
        ],
        "runaway": lambda: [_call(str(i), "read_note", {"title": "todo"}) for i in range(5)],
    },
}


def _registry(notes: dict[str, str]) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSpec("read_note", "Return the body of one note.", _READ, PermissionLevel.READ),
        lambda args: notes.get(str(args["title"]), ""),
    )

    def write(args: Mapping[str, Any]) -> str:
        notes[str(args["title"])] = str(args["body"])
        return f"saved note {args['title']!r}"

    registry.register(
        ToolSpec("write_note", "Create or overwrite a note.", _WRITE, PermissionLevel.WRITE),
        write,
    )
    return registry


def run_task(task: Task, candidate: str, turns: Sequence[ModelTurn]) -> Outcome:
    run, passed, reason = _execute(task, ScriptedModel(turns))
    return Outcome(
        task.id, candidate, passed, reason, run.stop_reason.value, run.steps, run.usage.total_tokens
    )


def _execute(task: Task, model: ModelClient) -> tuple[AgentRun, bool, str]:
    notes = dict(SEED_NOTES)
    registry = _registry(notes)
    guarded = GuardedRegistry(
        registry, PermissionPolicy(), ScriptedConfirmation(answers=[task.approve_writes] * 3)
    )
    loop = AgentLoop(model, registry, Budget(max_steps=task.max_steps), dispatcher=guarded)
    run = loop.run(task.prompt)
    passed, reason = task.check(run, notes)
    return run, passed, reason


def run_all() -> list[Outcome]:
    return [
        run_task(task, name, scripts[task.id]())
        for name, scripts in CANDIDATES.items()
        for task in TASKS
    ]


def to_markdown(outcomes: Sequence[Outcome]) -> str:
    lines = [
        "# Eval results (scripted models)",
        "",
        "Generated by `python -m agent_harness.evals --write`; do not edit by hand.",
        "The candidates are scripted turn lists, not real models: the table measures the",
        "harness and its scorers.",
        "",
        "| task | candidate | result | stop | steps | tokens | why |",
        "|---|---|---|---|---|---|---|",
    ]
    for o in outcomes:
        mark = "pass" if o.passed else "FAIL"
        lines.append(
            f"| {o.task} | {o.candidate} | {mark} | {o.stop_reason} | {o.steps} | {o.tokens} "
            f"| {o.reason} |"
        )
    lines += ["", "| candidate | passed |", "|---|---|"]
    for name in CANDIDATES:
        mine = [o for o in outcomes if o.candidate == name]
        lines.append(f"| {name} | {sum(o.passed for o in mine)}/{len(mine)} |")
    return "\n".join(lines) + "\n"


def to_json(outcomes: Sequence[Outcome]) -> str:
    rows = [
        {
            "task": o.task,
            "candidate": o.candidate,
            "passed": o.passed,
            "stop_reason": o.stop_reason,
            "steps": o.steps,
            "tokens": o.tokens,
            "reason": o.reason,
        }
        for o in outcomes
    ]
    return json.dumps(rows, indent=2) + "\n"


class _ErrorRecorder:
    """Keeps why the last model call failed; the loop itself only reports MODEL_ERROR.

    Only ``ModelCallError`` messages are kept (status codes and short reasons). Any other
    exception is reduced to its type name, so no key or response body reaches a report.
    """

    def __init__(self, inner: ModelClient) -> None:
        self._inner = inner
        self.error: str | None = None

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> ModelTurn:
        try:
            return self._inner.complete(messages, tools)
        except ModelCallError as error:
            self.error = str(error)
            raise
        except Exception as error:
            self.error = type(error).__name__
            raise


def run_endpoint(model: ModelClient, repeat: int) -> list[dict[str, Any]]:
    """Run every task ``repeat`` times on one model and aggregate per task."""
    rows: list[dict[str, Any]] = []
    for task in TASKS:
        stops: Counter[str] = Counter()
        failures: Counter[str] = Counter()
        latencies: list[float] = []
        usage = Usage()
        for _ in range(repeat):
            started = time.perf_counter()
            recorder = _ErrorRecorder(model)
            run, passed, reason = _execute(task, recorder)
            latencies.append(time.perf_counter() - started)
            stops[run.stop_reason.value] += 1
            usage = usage + run.usage
            if run.stop_reason is StopReason.MODEL_ERROR:
                # A run that broke is a failure even if its side effect already happened.
                passed, reason = False, f"model error: {recorder.error}"
            if not passed:
                failures[reason] += 1
        ok = repeat - failures.total()
        rows.append(
            {
                "task": task.id,
                "runs": repeat,
                "passed": ok,
                "pass_rate": ok / repeat,
                "stop_reasons": dict(stops),
                "failures": dict(failures),
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "latency_mean_s": round(sum(latencies) / repeat, 3),
                "latency_max_s": round(max(latencies), 3),
            }
        )
    return rows


def _counts(counts: Mapping[str, int]) -> str:
    text = "; ".join(f"{key} x{n}" for key, n in counts.items())
    return text.replace("|", "/") or "-"


def endpoint_markdown(model: str, rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# Eval results (OpenAI-compatible endpoint)",
        "",
        f"Model: `{model}`. Latency is wall-clock seconds per run (all model calls and tools).",
        "Tokens are totals over all runs, as reported by the endpoint (0 if it reports none).",
        "Tokens of rejected responses are not counted, so real consumption can be higher.",
        "",
        "| task | passed | pass rate | stop reasons | tokens in/out | latency mean/max s "
        "| failures |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['task']} | {r['passed']}/{r['runs']} | {r['pass_rate']:.0%} "
            f"| {_counts(r['stop_reasons'])} | {r['input_tokens']}/{r['output_tokens']} "
            f"| {r['latency_mean_s']}/{r['latency_max_s']} | {_counts(r['failures'])} |"
        )
    return "\n".join(lines) + "\n"


SCRIPTED_RESULTS = ("results.md", "results.json")


def _is_scripted_results(out: Path, out_dir: Path) -> bool:
    """True if writing ``out`` could replace scripted results, however the path is spelled."""
    real = out.resolve()  # follows symlinks and ".."
    if real.name.casefold() in SCRIPTED_RESULTS and real.parent.name.casefold() == "evals":
        return True
    # Hard links keep another name: compare with the files here and in this source checkout.
    folders = (out_dir, Path(__file__).resolve().parents[2] / "evals")
    protected = [folder / name for folder in folders for name in SCRIPTED_RESULTS]
    return real.exists() and any(p.exists() and real.samefile(p) for p in protected)


def _check_writable(out: Path) -> None:
    """Raise OSError now rather than after all the model calls."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        with out.open("ab"):  # append mode: the old report is left as it is
            pass
    else:
        with tempfile.TemporaryFile(dir=out.parent):
            pass


def _parse_args(argv: list[str], out_dir: Path) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m agent_harness.evals", allow_abbrev=False)
    parser.add_argument("--write", action="store_true", help="store the scripted results")
    parser.add_argument(
        "--base-url", help="OpenAI-compatible endpoint, e.g. http://localhost:8080/v1"
    )
    parser.add_argument("--model")
    parser.add_argument("--repeat", type=int, help="runs per task (default 1)")
    parser.add_argument("--out", type=Path, help="report path; JSON if it ends in .json")
    args, unknown = parser.parse_known_args(argv)
    if unknown:  # not echoed: a mistyped flag may carry a secret
        parser.error("unrecognized arguments")
    if args.base_url is None:
        if args.model is not None or args.repeat is not None or args.out is not None:
            parser.error("--model, --repeat and --out need --base-url")
        return args
    if args.model is None or args.out is None:
        parser.error("--base-url needs --model and --out")
    if args.write:
        parser.error("--write stores the scripted results; it cannot be used with --base-url")
    if args.repeat is not None and args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if _is_scripted_results(args.out, out_dir):
        parser.error("--out points at the scripted results; choose another path")
    if args.out.is_dir():
        parser.error("--out is a directory")
    try:
        _check_writable(args.out)
    except OSError as error:
        parser.error(f"cannot write --out ({type(error).__name__})")
    return args


def _main_endpoint(args: argparse.Namespace, http: HttpPost | None) -> int:
    repeat: int = 1 if args.repeat is None else args.repeat
    out: Path = args.out
    config = OpenAICompatConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=os.environ.get("AGENT_HARNESS_API_KEY") or None,
    )
    rows = run_endpoint(OpenAICompatModel(config, http), repeat)
    table = endpoint_markdown(args.model, rows)
    print(table, end="")
    report = json.dumps({"model": args.model, "repeat": repeat, "tasks": rows}, indent=2) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report if out.suffix == ".json" else table, encoding="utf-8")
    return 0


def main(
    argv: list[str] | None = None,
    out_dir: Path = Path("evals"),
    http: HttpPost | None = None,
) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv, out_dir)
    if args.base_url is not None:
        return _main_endpoint(args, http)
    outcomes = run_all()
    table = to_markdown(outcomes)
    print(table, end="")
    if args.write:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.md").write_text(table, encoding="utf-8")
        (out_dir / "results.json").write_text(to_json(outcomes), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
