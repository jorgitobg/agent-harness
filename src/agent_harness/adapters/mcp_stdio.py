"""MCP stdio client: registers a server's tools in a ``ToolRegistry``. Tools only.

Needs the optional extra: ``pip install 'agent-harness[mcp]'``.

The server is not trusted:

- permission levels come from the caller's mapping; unlisted tools are ``WRITE`` (the default
  policy asks). Server annotations such as ``readOnlyHint`` are ignored;
- it gets only the SDK's minimal environment (HOME, PATH, ...) plus what the caller passes;
- names and input schemas are checked before anything is registered;
- results, errors and descriptions are truncated, and every call has a timeout.

The registry alone enforces no permissions: run calls through ``GuardedRegistry``.

The agent loop is synchronous, so the session lives on a private event loop in a helper thread.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import re
import threading
from collections.abc import Callable, Coroutine, Mapping, Sequence
from typing import Any

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from agent_harness.adapters.mcp_guards import check_schema, truncate
from agent_harness.application.registry import ToolRegistrationError, ToolRegistry
from agent_harness.domain.tools import JSONObject, PermissionLevel, ToolHandler, ToolSpec

_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_MAX_DESCRIPTION = 1000
_MAX_ERROR = 300
_MAX_PAGES = 100
_SHUTDOWN_S = 15.0


class McpError(RuntimeError):
    """The server could not be started, or a request to it failed."""


class McpStdioClient:
    """One server process and one long-lived session.

    Use it as a context manager (or ``start()`` / ``close()``). Calls are serialised. After
    ``close()`` the registered tools fail; the server is not restarted behind the caller's back.
    """

    def __init__(
        self,
        command: str,
        args: Sequence[str] = (),
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        call_timeout_s: float = 30.0,
        start_timeout_s: float = 30.0,
        max_output_chars: int = 20_000,
    ) -> None:
        self._params = StdioServerParameters(
            command=command,
            args=list(args),
            env=None if env is None else dict(env),
            cwd=cwd,
        )
        self.call_timeout_s = call_timeout_s
        self.start_timeout_s = start_timeout_s
        self.max_output_chars = max_output_chars
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._session: ClientSession | None = None

    def __enter__(self) -> McpStdioClient:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            loop = asyncio.new_event_loop()
            ready: concurrent.futures.Future[tuple[ClientSession, asyncio.Event]] = (
                concurrent.futures.Future()
            )
            serve = loop.create_task(self._serve(ready))  # loop is not running yet: safe
            thread = threading.Thread(
                target=_run, args=(loop, serve), name="mcp-stdio-session", daemon=True
            )
            thread.start()
            try:
                session, stop = ready.result(timeout=self.start_timeout_s)
            except BaseException as error:
                # Cancelling the serving task also stops a half-started process.
                if not loop.is_closed():
                    loop.call_soon_threadsafe(serve.cancel)
                thread.join(timeout=_SHUTDOWN_S)
                if not isinstance(error, Exception):
                    raise
                raise McpError(
                    f"could not start MCP server: {type(error).__name__}: {error}"[:_MAX_ERROR]
                ) from error
            self._thread, self._loop, self._stop, self._session = thread, loop, stop, session

    def close(self) -> None:
        with self._lock:
            thread, loop, stop = self._thread, self._loop, self._stop
            self._thread = self._loop = self._stop = self._session = None
        if thread is None or loop is None or stop is None:
            return
        if not loop.is_closed():
            loop.call_soon_threadsafe(stop.set)
        thread.join(timeout=_SHUTDOWN_S)

    def register_tools(
        self,
        registry: ToolRegistry,
        *,
        levels: Mapping[str, PermissionLevel] | None = None,
        prefix: str = "",
    ) -> tuple[str, ...]:
        """Register every server tool, or none. Returns the registered names.

        ``levels`` is keyed by the server's tool names (without ``prefix``). A key that matches
        no tool is an error, so a typo cannot go unnoticed.
        """
        levels = levels or {}
        tools = self._list_tools()
        unknown = set(levels) - {tool.name for tool in tools}
        if unknown:
            raise ToolRegistrationError(
                f"levels given for tools the server lacks: {', '.join(sorted(unknown))}"
            )
        pending: list[tuple[ToolSpec, ToolHandler]] = []
        seen: set[str] = set()
        for tool in tools:
            name = prefix + tool.name
            if not _TOOL_NAME.fullmatch(name):
                raise ToolRegistrationError(f"unusable tool name from server: {name[:80]!r}")
            if name in registry or name in seen:
                raise ToolRegistrationError(f"tool name collision: {name}")
            seen.add(name)
            check_schema(name, tool.input_schema)
            description = (tool.description or "").strip() or f"MCP tool {name}"
            spec = ToolSpec(
                name,
                description[:_MAX_DESCRIPTION],
                tool.input_schema,
                levels.get(tool.name, PermissionLevel.WRITE),
            )
            pending.append((spec, self._handler(tool.name)))
        for spec, handler in pending:
            registry.register(spec, handler)
        return tuple(spec.name for spec, _ in pending)

    def _handler(self, tool: str) -> ToolHandler:
        def handle(arguments: Mapping[str, Any]) -> str:
            return self._call(tool, dict(arguments))

        return handle

    def _call(self, tool: str, arguments: JSONObject) -> str:
        result = self._request(lambda session: session.call_tool(tool, arguments))
        parts = [
            block.text if isinstance(block, types.TextContent) else f"[{block.type} omitted]"
            for block in result.content
        ]
        if not parts and result.structured_content is not None:
            parts = [json.dumps(result.structured_content)]
        text = "\n".join(parts)
        if result.is_error:
            raise McpError(truncate(text, _MAX_ERROR))
        return truncate(text, self.max_output_chars)

    def _list_tools(self) -> list[types.Tool]:
        tools: list[types.Tool] = []
        cursor: str | None = None
        for _ in range(_MAX_PAGES):
            params = None if cursor is None else types.PaginatedRequestParams(cursor=cursor)
            page = self._request(lambda session, p=params: session.list_tools(params=p))
            tools.extend(page.tools)
            cursor = page.next_cursor
            if cursor is None:
                return tools
        raise McpError(f"server returned more than {_MAX_PAGES} pages of tools")

    def _request[T](self, make: _Request[T]) -> T:
        # The lock makes close() wait for the call in flight, which the timeout bounds.
        with self._lock:
            session, loop = self._session, self._loop
            if session is None or loop is None or loop.is_closed():
                raise McpError("MCP session is not running")
            coroutine = asyncio.wait_for(make(session), self.call_timeout_s)
            future = asyncio.run_coroutine_threadsafe(coroutine, loop)
            try:
                # The margin is a backstop for a session thread that stopped answering.
                return future.result(timeout=self.call_timeout_s + 5)
            except TimeoutError as error:
                raise McpError(f"MCP request timed out after {self.call_timeout_s}s") from error
            except Exception as error:
                raise McpError(truncate(f"MCP request failed: {error}", _MAX_ERROR)) from error
            finally:
                future.cancel()  # no-op once done

    async def _serve(
        self, ready: concurrent.futures.Future[tuple[ClientSession, asyncio.Event]]
    ) -> None:
        # The transport and session contexts must be entered and left by this one task.
        stop = asyncio.Event()
        try:
            async with (
                stdio_client(self._params) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                ready.set_result((session, stop))
                await stop.wait()
        except BaseException as error:
            if not ready.done():
                ready.set_exception(error)
            elif not isinstance(error, Exception):
                raise


type _Request[T] = Callable[[ClientSession], Coroutine[Any, Any, T]]


def _run(loop: asyncio.AbstractEventLoop, serve: asyncio.Task[None]) -> None:
    try:
        loop.run_until_complete(serve)
    except asyncio.CancelledError:
        pass
    finally:
        loop.close()
