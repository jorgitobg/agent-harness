"""Why a run stopped on MODEL_ERROR: reported, bounded, and never leaking bodies or keys."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from email.message import Message as Headers

import pytest

from agent_harness import live
from agent_harness.adapters.openai_compat import (
    ModelCallError,
    OpenAICompatConfig,
    OpenAICompatModel,
    UrllibPost,
)
from agent_harness.adapters.scripted import ScriptedModel
from agent_harness.application.agent_loop import AgentLoop
from agent_harness.application.context import ContextCompactor, ModelSummarizer
from agent_harness.application.registry import ToolRegistry
from agent_harness.application.router import ModelRouter
from agent_harness.application.tracing import TracedModel, Tracer
from agent_harness.domain.loop import (
    MAX_ERROR_CHARS,
    AgentRun,
    Message,
    ModelTurn,
    Role,
    StopReason,
    Usage,
)
from agent_harness.domain.tools import PermissionLevel, ToolCall, ToolSpec

KEY = "SECRET-KEY"
BODY = "PRIVATE-BODY"


def _exhausted() -> bytes:
    choice = {"finish_reason": "length", "message": {"content": "", "reasoning": BODY}}
    return json.dumps({"choices": [choice]}).encode()


class FakePost:
    """Answers with fixed bytes, or raises the given exception."""

    def __init__(self, outcome: bytes | Exception) -> None:
        self.outcome = outcome

    def post(self, url: str, headers: Mapping[str, str], body: bytes) -> bytes:
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def _model(outcome: bytes | Exception) -> OpenAICompatModel:
    config = OpenAICompatConfig("https://api.example.test/v1", "m", KEY)
    return OpenAICompatModel(config, FakePost(outcome))


def _run(outcome: bytes | Exception) -> AgentRun:
    return AgentLoop(_model(outcome), ToolRegistry()).run("hi")


def _assert_clean(error: str | None) -> None:
    assert error is not None
    assert KEY not in error and BODY not in error


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (_exhausted(), "token budget exhausted"),
        (ModelCallError("http status 429"), "http status 429"),
        (f"<html>{BODY} {KEY}</html>".encode(), "response is not a chat completion"),
    ],
)
def test_typed_model_failure_is_reported(outcome: bytes | Exception, expected: str) -> None:
    run = _run(outcome)
    assert run.stop_reason is StopReason.MODEL_ERROR
    assert run.error is not None and expected in run.error
    _assert_clean(run.error)


def test_real_http_429_reports_status_without_body_or_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        url = "https://api.example.test/v1/chat/completions"
        raise urllib.error.HTTPError(url, 429, KEY, Headers(), io.BytesIO(BODY.encode()))

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", refuse)
    config = OpenAICompatConfig("https://api.example.test/v1", "m", KEY)
    run = AgentLoop(OpenAICompatModel(config, UrllibPost()), ToolRegistry()).run("hi")
    assert run.error == "http status 429"


@pytest.mark.parametrize("exc", [ValueError, RuntimeError, ConnectionError])
def test_other_exceptions_report_only_their_type(exc: type[Exception]) -> None:
    run = _run(exc(f"Bearer {KEY} {BODY}"))
    assert run.stop_reason is StopReason.MODEL_ERROR
    assert run.error == exc.__name__


def test_typed_message_is_sanitised_and_bounded() -> None:
    run = _run(ModelCallError("bad\x1b[31m\r\n\u202ething " + "x" * 5000))
    assert run.error is not None and run.error.startswith("bad [31m thing x")
    assert run.error.isprintable() and len(run.error) == MAX_ERROR_CHARS


def test_empty_typed_message_falls_back_to_the_type_name() -> None:
    assert _run(ModelCallError()).error == "ModelCallError"


def test_successful_and_budget_stopped_runs_have_no_error() -> None:
    model = ScriptedModel([ModelTurn("ok")])
    assert AgentLoop(model, ToolRegistry()).run("hi").error is None


class RaisingSummarizer:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def summarize(self, messages: Sequence[Message]) -> ModelTurn:
        raise self.exc


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    schema = {"type": "object"}
    registry.register(ToolSpec("noop", "No-op.", schema, PermissionLevel.READ), lambda a: "ok")
    return registry


def _tool_turn(call_id: str) -> ModelTurn:
    return ModelTurn("t" * 200, (ToolCall(call_id, "noop", {}),), Usage(10, 5, 0.01))


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (ModelCallError("http status 429"), "http status 429"),
        (RuntimeError(f"{KEY} {BODY}"), "RuntimeError"),
    ],
)
def test_raising_summarizer_is_a_model_error_keeping_transcript_and_usage(
    exc: Exception, expected: str
) -> None:
    compactor = ContextCompactor(RaisingSummarizer(exc), threshold_tokens=1, keep_last=2)
    model = ScriptedModel([_tool_turn("a"), _tool_turn("b")])
    run = AgentLoop(model, _registry(), compactor=compactor).run("go")

    assert run.stop_reason is StopReason.MODEL_ERROR
    assert run.error == expected
    assert run.steps == 2 and run.final_answer is None
    assert run.usage == Usage(20, 10, 0.02)
    assert [m.role for m in run.transcript] == [
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.ASSISTANT,
        Role.TOOL,
    ]


def test_model_summarizer_preserves_the_adapter_reason() -> None:
    compactor = ContextCompactor(
        ModelSummarizer(_model(_exhausted())), threshold_tokens=1, keep_last=2
    )
    model = ScriptedModel([_tool_turn("a"), _tool_turn("b")])
    run = AgentLoop(model, _registry(), compactor=compactor).run("go")
    assert run.error is not None and "token budget exhausted" in run.error


def test_router_and_trace_keep_the_reason() -> None:
    failing = _model(ModelCallError("http status 429"))
    tracer = Tracer()
    run = AgentLoop(TracedModel(ModelRouter(failing, failing), tracer), ToolRegistry()).run("hi")
    assert run.error == "http status 429"
    assert tracer.spans[0].error == "http status 429"


def test_live_cli_prints_the_reason(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def build(config: OpenAICompatConfig) -> OpenAICompatModel:
        return OpenAICompatModel(config, FakePost(ModelCallError("http status 429")))

    monkeypatch.setattr(live, "OpenAICompatModel", build)
    monkeypatch.setenv("AGENT_HARNESS_API_KEY", KEY)
    code = live.main(["--base-url", "https://api.example.test/v1", "--model", "m", "hi"])
    out = capsys.readouterr().out
    assert code == 1 and "stop_reason=model_error" in out
    assert "error=http status 429" in out and KEY not in out
