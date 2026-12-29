"""End-to-end tests of the MCP stdio adapter against a real server subprocess."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")

from agent_harness import mcp_demo
from agent_harness.adapters.confirmation import ScriptedConfirmation
from agent_harness.adapters.mcp_stdio import McpError, McpStdioClient
from agent_harness.adapters.scripted import ScriptedModel
from agent_harness.application.agent_loop import AgentLoop
from agent_harness.application.guardrails import GuardedRegistry
from agent_harness.application.registry import ToolRegistrationError, ToolRegistry
from agent_harness.domain.loop import ModelTurn, StopReason
from agent_harness.domain.policy import PermissionPolicy
from agent_harness.domain.tools import PermissionLevel, ToolCall, ToolErrorKind, ToolSpec

SERVER = str(Path(__file__).parent / "fixtures" / "mcp_server.py")


def make_client(*extra: str, **options: Any) -> McpStdioClient:
    return McpStdioClient(sys.executable, [SERVER, *extra], **options)


@pytest.fixture(scope="module")
def client() -> Iterator[McpStdioClient]:
    with make_client(max_output_chars=200) as running:
        yield running


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(f"c-{name}", name, arguments)


def registered(client: McpStdioClient, **levels: PermissionLevel) -> ToolRegistry:
    registry = ToolRegistry()
    client.register_tools(registry, levels=levels)
    return registry


def test_agent_loop_drives_server_and_denies_unlisted_tool(
    client: McpStdioClient, tmp_path: Path
) -> None:
    registry = registered(client, add=PermissionLevel.READ)
    operator = ScriptedConfirmation([])  # nobody there to answer
    marker = tmp_path / "marker"
    model = ScriptedModel(
        [
            ModelTurn(tool_calls=(call("add", a=2, b=3),)),
            ModelTurn(tool_calls=(call("write_marker", path=str(marker)),)),
            ModelTurn(text="done"),
        ]
    )
    guarded = GuardedRegistry(registry, PermissionPolicy(), operator)

    run = AgentLoop(model, registry, dispatcher=guarded).run("go")

    added, written = [m.tool_result for m in run.transcript if m.tool_result]
    assert run.stop_reason is StopReason.FINAL_ANSWER
    assert added.ok and added.output == "5"
    assert written.error_kind is ToolErrorKind.DENIED
    assert operator.asked == [("write_marker", "write")]
    assert not marker.exists()


def test_approved_write_runs(client: McpStdioClient, tmp_path: Path) -> None:
    registry = registered(client)
    guarded = GuardedRegistry(registry, PermissionPolicy(), ScriptedConfirmation([True]))
    marker = tmp_path / "marker"

    assert guarded.dispatch(call("write_marker", path=str(marker))).ok
    assert marker.read_text() == "written"


def test_input_schema_is_registered_and_enforced(client: McpStdioClient) -> None:
    registry = registered(client)
    tool = registry.get("add")
    assert tool is not None
    assert tool.spec.input_schema["required"] == ["a", "b"]
    assert tool.spec.level is PermissionLevel.WRITE
    bad = registry.dispatch(call("add", a="two", b=1))
    assert bad.error_kind is ToolErrorKind.INVALID_ARGUMENTS


def test_server_error_is_a_bounded_failed_result(client: McpStdioClient) -> None:
    result = registered(client).dispatch(call("fail"))

    assert not result.ok
    assert result.error_kind is ToolErrorKind.EXECUTION_FAILED
    assert result.error_message is not None
    assert "boom" in result.error_message
    assert len(result.error_message) < 400


def test_timeout_is_a_failed_result_and_session_survives() -> None:
    with make_client(call_timeout_s=1.0) as slow:
        registry = registered(slow)
        started = time.monotonic()
        result = registry.dispatch(call("sleep", seconds=30))

        assert result.error_kind is ToolErrorKind.EXECUTION_FAILED
        assert "timed out" in (result.error_message or "")
        assert time.monotonic() - started < 10
        assert registry.dispatch(call("add", a=1, b=1)).output == "2"


def test_output_is_truncated(client: McpStdioClient) -> None:
    result = registered(client).dispatch(call("big", size=10_000))

    assert result.ok
    assert result.output.startswith("y" * 200)
    assert result.output.endswith("[truncated 9800 characters]")


def test_server_does_not_inherit_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FIXTURE_SECRET", "s3cret")
    with make_client(env={"EXPLICIT": "yes"}) as isolated:
        registry = registered(isolated)
        assert registry.dispatch(call("env", key="FIXTURE_SECRET")).output == "<unset>"
        assert registry.dispatch(call("env", key="EXPLICIT")).output == "yes"


@pytest.mark.skipif(sys.platform == "win32", reason="signal 0 is POSIX")
def test_close_stops_the_subprocess_and_later_calls_fail() -> None:
    with make_client() as short:
        registry = registered(short)
        server_pid = int(registry.dispatch(call("pid")).output)
    short.close()  # idempotent

    with pytest.raises(ProcessLookupError):
        os.kill(server_pid, 0)
    after = registry.dispatch(call("add", a=1, b=1))
    assert after.error_kind is ToolErrorKind.EXECUTION_FAILED


def test_server_crash_is_a_failed_result() -> None:
    with make_client(call_timeout_s=5.0) as doomed:
        registry = registered(doomed)
        for name in ("crash", "pid"):
            result = registry.dispatch(call(name))
            assert result.error_kind is ToolErrorKind.EXECUTION_FAILED


def test_startup_failure_raises_typed_error() -> None:
    broken = McpStdioClient(sys.executable, ["-c", "raise SystemExit(1)"], start_timeout_s=20.0)
    with pytest.raises(McpError):
        broken.start()


def test_collision_registers_nothing(client: McpStdioClient) -> None:
    registry = ToolRegistry()
    registry.register(ToolSpec("pid", "local", {"type": "object"}), lambda _: 0)

    with pytest.raises(ToolRegistrationError, match="pid"):
        client.register_tools(registry)
    assert len(registry) == 1


def test_prefix_avoids_collision(client: McpStdioClient) -> None:
    registry = registered(client)
    names = client.register_tools(registry, prefix="other_", levels={"add": PermissionLevel.READ})

    assert "other_add" in names
    tool = registry.get("other_add")
    assert tool is not None and tool.spec.level is PermissionLevel.READ
    assert registry.dispatch(call("other_add", a=1, b=2)).output == "3"


def test_level_for_unknown_tool_is_rejected(client: McpStdioClient) -> None:
    registry = ToolRegistry()
    with pytest.raises(ToolRegistrationError, match="ad"):
        client.register_tools(registry, levels={"ad": PermissionLevel.READ})
    assert len(registry) == 0


def test_unusable_tool_name_registers_nothing() -> None:
    with make_client("--dotted") as dotted:
        registry = ToolRegistry()
        with pytest.raises(ToolRegistrationError, match=r"files\.read"):
            dotted.register_tools(registry)
        assert len(registry) == 0


def test_demo_refuses_the_unlisted_tool(capsys: pytest.CaptureFixture[str]) -> None:
    mcp_demo.main()

    out = capsys.readouterr().out
    assert "tool add: {'ok': True, 'output': '5'}" in out
    assert "'error': 'denied'" in out
