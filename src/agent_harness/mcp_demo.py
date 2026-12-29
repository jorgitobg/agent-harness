"""Offline MCP demo: ``python -m agent_harness.mcp_demo`` (needs ``agent-harness[mcp]``).

Starts a small bundled server over stdio and drives it with a scripted model. No operator is
attached, so the unlisted tool is refused.
"""

from __future__ import annotations

import sys

from mcp.server.mcpserver import MCPServer

from agent_harness.adapters.confirmation import ScriptedConfirmation
from agent_harness.adapters.mcp_stdio import McpStdioClient
from agent_harness.adapters.scripted import ScriptedModel
from agent_harness.application.agent_loop import AgentLoop
from agent_harness.application.guardrails import GuardedRegistry
from agent_harness.application.registry import ToolRegistry
from agent_harness.domain.loop import ModelTurn
from agent_harness.domain.policy import PermissionPolicy
from agent_harness.domain.tools import PermissionLevel, ToolCall


def serve() -> None:
    server = MCPServer("demo", log_level="WARNING")

    @server.tool()
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    @server.tool()
    def save(text: str) -> str:
        """Pretend to save a note."""
        return f"saved {text!r}"

    server.run("stdio")


def main() -> None:
    model = ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("c1", "add", {"a": 2, "b": 3}),)),
            ModelTurn(tool_calls=(ToolCall("c2", "save", {"text": "5"}),)),
            ModelTurn(text="Added; saving was refused."),
        ]
    )
    with McpStdioClient(sys.executable, ["-m", "agent_harness.mcp_demo", "--serve"]) as client:
        registry = ToolRegistry()
        client.register_tools(registry, levels={"add": PermissionLevel.READ})
        # An empty script has no answer to give, which the guard treats as a refusal.
        guarded = GuardedRegistry(registry, PermissionPolicy(), ScriptedConfirmation([]))
        run = AgentLoop(model, registry, dispatcher=guarded).run("Add 2 and 3, then save it.")
    for message in run.transcript:
        if result := message.tool_result:
            print(f"tool {result.name}: {result.for_model()}")
    print(f"stop_reason={run.stop_reason} final_answer={run.final_answer!r}")


if __name__ == "__main__":
    serve() if "--serve" in sys.argv else main()
