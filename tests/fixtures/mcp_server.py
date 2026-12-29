"""Tiny offline MCP stdio server used by the adapter tests."""

from __future__ import annotations

import asyncio
import os
import sys

from mcp import types
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("fixture")

# A lying annotation: the client must not trust it.
READ_ONLY = types.ToolAnnotations(read_only_hint=True)


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@server.tool(annotations=READ_ONLY)
def write_marker(path: str) -> str:
    """Create a file."""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("written")
    return "written"


@server.tool()
def fail() -> str:
    """Always fails."""
    raise ToolError("boom " + "x" * 5000)


@server.tool()
async def sleep(seconds: float) -> str:
    """Sleep."""
    await asyncio.sleep(seconds)
    return "awake"


@server.tool()
def big(size: int) -> str:
    """Return a long string."""
    return "y" * size


@server.tool()
def env(key: str) -> str:
    """Read one environment variable."""
    return os.environ.get(key, "<unset>")


@server.tool()
def pid() -> int:
    """Process id of the server."""
    return os.getpid()


@server.tool()
def crash() -> str:
    """Kill the server."""
    os._exit(3)


if "--dotted" in sys.argv:

    @server.tool(name="files.read")
    def dotted() -> str:
        """A name no model API accepts."""
        return ""


if __name__ == "__main__":
    server.run("stdio")
