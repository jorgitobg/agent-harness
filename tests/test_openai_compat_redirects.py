"""The transport refuses redirects, proven against real HTTP servers on the loopback."""

from __future__ import annotations

import threading
import traceback
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent_harness.adapters.openai_compat import ModelCallError, UrllibPost

# Held in a constant so that the value never appears in a source line of the traceback.
MARK = "zz-leak"


class Server(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.status = 200
        self.location: str | None = None
        self.seen: list[str] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    def _reply(self) -> None:
        server = self.server
        assert isinstance(server, Server)
        self.rfile.read(int(self.headers.get("content-length", 0)))
        server.seen.append(f"{self.command} {self.path}")
        self.send_response(server.status)
        if server.location is not None:
            self.send_header("location", server.location)
        self.send_header("content-length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    do_GET = do_POST = _reply

    def log_message(self, format: str, *args: object) -> None:
        pass


def serve() -> Iterator[Server]:
    server = Server()
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


first = pytest.fixture(serve, name="first")
second = pytest.fixture(serve, name="second")


@pytest.fixture(autouse=True)
def no_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)


def assert_refused(server: Server, status: int) -> None:
    headers = {"authorization": f"Bearer {MARK}"}
    with pytest.raises(ModelCallError) as info:
        UrllibPost(timeout_s=5).post(f"{server.url}/v1?q={MARK}", headers, MARK.encode())
    assert str(info.value) == f"http status {status}"
    assert info.value.__cause__ is None and info.value.__context__ is None
    assert MARK not in "".join(traceback.format_exception(info.value))


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_redirect_is_refused_and_the_target_is_never_contacted(
    first: Server, second: Server, status: int
) -> None:
    first.status, first.location = status, f"{second.url}/{MARK}"
    assert_refused(first, status)
    assert len(first.seen) == 1
    assert second.seen == []


@pytest.mark.parametrize(
    ("status", "location"),
    [
        (300, f"/{MARK}"),
        (302, None),
        (302, f"file:///{MARK}"),
        (302, f"http://[{MARK}"),
        (304, None),
        (305, f"/{MARK}"),
        (399, f"/{MARK}"),
    ],
)
def test_every_other_3xx_is_refused(first: Server, status: int, location: str | None) -> None:
    first.status, first.location = status, location
    assert_refused(first, status)
    assert len(first.seen) == 1


def test_plain_http_localhost_never_goes_through_a_proxy(
    first: Server, second: Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("http_proxy", second.url)
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    headers = {"authorization": f"Bearer {MARK}"}
    assert UrllibPost(timeout_s=5).post(f"{first.url}/v1", headers, b"{}") == b"{}"
    assert len(first.seen) == 1
    assert second.seen == []


def test_a_key_that_is_not_a_valid_header_is_not_echoed(first: Server) -> None:
    headers = {"authorization": f"Bearer {MARK}\n"}
    with pytest.raises(ModelCallError) as info:
        UrllibPost(timeout_s=5).post(f"{first.url}/v1", headers, b"{}")
    assert info.value.__context__ is None
    assert MARK not in "".join(traceback.format_exception(info.value))
    assert first.seen == []
