"""Server-supplied schemas must not be able to crash a run."""

from typing import Any

import pytest

from agent_harness.adapters.confirmation import ScriptedConfirmation
from agent_harness.adapters.mcp_guards import check_schema
from agent_harness.adapters.scripted import ScriptedModel
from agent_harness.application.agent_loop import AgentLoop
from agent_harness.application.guardrails import GuardedRegistry
from agent_harness.application.registry import ToolRegistrationError, ToolRegistry
from agent_harness.domain.loop import ModelTurn, StopReason
from agent_harness.domain.policy import PermissionPolicy
from agent_harness.domain.tools import ToolCall, ToolErrorKind, ToolSpec

# Schemas that pass plain registration but make jsonschema raise while validating.
CRASHING: list[dict[str, Any]] = [
    {"type": "object", "$ref": "#"},
    {"type": "object", "title": "t", "properties": {"x": {"$ref": "#/title"}}},
    {"type": "object", "$defs": {"a%20b": {}}, "properties": {"x": {"$ref": "#/$defs/a%20b"}}},
]


UNSAFE: list[dict[str, Any]] = [
    *CRASHING,
    {"type": "object", "allOf": [{"$ref": "#"}]},
    {
        "type": "object",
        "$defs": {"a": {"anyOf": [{"$ref": "#/$defs/b"}]}, "b": {"not": {"$ref": "#/$defs/a"}}},
        "properties": {"x": {"$ref": "#/$defs/a"}},
    },
    {"type": "object", "anyOf": [{}], "properties": {"x": {"$ref": "#/anyOf/1"}}},
    {"type": "object", "anyOf": [{}], "properties": {"x": {"$ref": "#/anyOf/-1"}}},
    {"type": "object", "anyOf": [{}], "properties": {"x": {"$ref": "#/anyOf"}}},
]


@pytest.mark.parametrize("schema", UNSAFE)
def test_crashing_schema_is_rejected(schema: dict[str, Any]) -> None:
    with pytest.raises(ToolRegistrationError):
        check_schema("t", schema)


SAFE: list[dict[str, Any]] = [
    {"type": "object", "properties": {"child": {"$ref": "#"}}},
    {"type": "object", "anyOf": [{"required": []}], "properties": {"x": {"$ref": "#/anyOf/0"}}},
    {"type": "object", "$defs": {"n": True}, "allOf": [{"$ref": "#/$defs/n"}]},
]


@pytest.mark.parametrize("schema", SAFE)
def test_safe_reference_is_accepted_and_validates(schema: dict[str, Any]) -> None:
    check_schema("t", schema)
    registry = ToolRegistry()
    registry.register(ToolSpec("t", "t", schema), lambda _: "ran")

    assert registry.dispatch(ToolCall("c", "t", {"child": {"child": {}}, "x": {}})).ok


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("schema", CRASHING)
def test_validation_crash_is_a_failed_result_in_the_loop(
    schema: dict[str, Any], guarded: bool
) -> None:
    ran: list[object] = []
    registry = ToolRegistry()
    registry.register(ToolSpec("t", "t", schema), ran.append)
    operator = ScriptedConfirmation([])
    model = ScriptedModel(
        [ModelTurn(tool_calls=(ToolCall("c", "t", {"x": 1}),)), ModelTurn(text="done")]
    )
    dispatcher = GuardedRegistry(registry, PermissionPolicy(), operator) if guarded else registry

    run = AgentLoop(model, registry, dispatcher=dispatcher).run("go")

    (result,) = [m.tool_result for m in run.transcript if m.tool_result]
    assert run.stop_reason is StopReason.FINAL_ANSWER
    assert result.error_kind is ToolErrorKind.EXECUTION_FAILED
    assert ran == [] and operator.asked == []
