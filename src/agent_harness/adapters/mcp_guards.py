"""Checks on what an MCP server sends. No ``mcp`` import, so they are tested without the extra."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
from typing import cast

from agent_harness.application.registry import ToolRegistrationError, ToolRegistry
from agent_harness.domain.tools import JSONObject, ToolSpec

# Keywords whose subschemas apply to the same instance, without descending into it.
_IN_PLACE_ONE = ("not", "if", "then", "else")
_IN_PLACE_LIST = ("allOf", "anyOf", "oneOf")


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[truncated {len(text) - limit} characters]"


def check_schema(name: str, schema: JSONObject) -> None:
    """Reject schemas the registry cannot take, or that would break validation.

    ``jsonschema`` can fetch a remote ``$ref`` over the network, a dangling one raises
    during validation and a cycle that never descends into the instance recurses forever.
    So only plain local JSON pointers to a schema (object or boolean) are accepted.
    """
    ToolRegistry().register(ToolSpec(name, name, schema), lambda _: None)
    graph: dict[int, list[int]] = {}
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
            applied = _in_place(mapping)
            ref = mapping.get("$ref")
            if isinstance(ref, str):
                target = _resolve(schema, ref)
                if not isinstance(target, dict | bool):
                    raise ToolRegistrationError(f"schema of {name} has a non-local/dangling $ref")
                applied.append(cast("object", target))
            graph[id(mapping)] = [id(child) for child in applied]
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as exc:
        raise ToolRegistrationError(f"schema of {name} has a self-referencing $ref") from exc


def _in_place(mapping: JSONObject) -> list[object]:
    found: list[object] = [mapping[key] for key in _IN_PLACE_ONE if key in mapping]
    for key in _IN_PLACE_LIST:
        branches = mapping.get(key)
        if isinstance(branches, list):
            found.extend(cast("list[object]", branches))
    dependent = mapping.get("dependentSchemas")
    if isinstance(dependent, dict):
        found.extend(cast("JSONObject", dependent).values())
    return found


def _resolve(schema: JSONObject, ref: str) -> object:
    """The target of a local JSON pointer, or ``None``. Percent-encoding is not supported."""
    if "%" in ref or (ref != "#" and not ref.startswith("#/")):
        return None
    node = cast("object", schema)
    for part in ref.split("/")[1:]:
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict):
            mapping = cast("JSONObject", node)
            if key not in mapping:
                return None
            node = mapping[key]
        elif isinstance(node, list):
            items = cast("list[object]", node)
            # Matching against the valid indexes rejects "-1", "01" and huge numbers.
            index = next((i for i in range(len(items)) if str(i) == key), None)
            if index is None:
                return None
            node = items[index]
        else:
            return None
    return node
