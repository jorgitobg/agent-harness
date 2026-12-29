import pytest

from agent_harness.adapters.mcp_guards import check_schema, truncate
from agent_harness.application.registry import ToolRegistrationError


def test_truncate_marks_what_was_dropped() -> None:
    assert truncate("abc", 3) == "abc"
    assert truncate("abcdef", 3) == "abc\n[truncated 3 characters]"


@pytest.mark.parametrize(
    "extra",
    [
        {"$ref": "https://example.invalid/schema.json"},
        {"$ref": "#/$defs/missing"},
        {"$dynamicRef": "#node"},
        {"$id": "https://example.invalid/"},
    ],
)
def test_schema_with_unsafe_reference_is_rejected(extra: dict[str, str]) -> None:
    with pytest.raises(ToolRegistrationError):
        check_schema("t", {"type": "object", "properties": {"x": extra}})


def test_local_reference_is_accepted() -> None:
    check_schema(
        "t",
        {"type": "object", "$defs": {"n": {}}, "properties": {"x": {"$ref": "#/$defs/n"}}},
    )
