"""Checks on what an MCP server sends. No ``mcp`` import, so they are tested without the extra."""

from __future__ import annotations

from typing import Any, cast

from agent_harness.application.registry import ToolRegistrationError, ToolRegistry
from agent_harness.domain.tools import JSONObject, ToolSpec


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[truncated {len(text) - limit} characters]"


def check_schema(name: str, schema: JSONObject) -> None:
    """Reject schemas the registry cannot take, or that would make it leave the document.

    ``jsonschema`` can fetch a remote ``$ref`` over the network, and a dangling one raises
    during validation, so only local JSON pointers that resolve are accepted.
    """
    ToolRegistry().register(ToolSpec(name, name, schema), lambda _: None)
    pending: list[object] = [schema]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(cast("list[object]", node))
        elif isinstance(node, dict):
            mapping = cast("JSONObject", node)
            pending.extend(mapping.values())
            if {"$id", "$dynamicRef", "$recursiveRef"} & mapping.keys():
                raise ToolRegistrationError(f"unsupported schema reference keyword in {name}")
            ref = mapping.get("$ref")
            if isinstance(ref, str) and not _resolves(schema, ref):
                raise ToolRegistrationError(f"schema of {name} has a non-local or dangling $ref")


def _resolves(schema: JSONObject, ref: str) -> bool:
    if ref != "#" and not ref.startswith("#/"):
        return False
    node: Any = schema
    for part in ref.split("/")[1:]:
        key = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or key not in node:
            return False
        node = cast("JSONObject", node)[key]
    return True
