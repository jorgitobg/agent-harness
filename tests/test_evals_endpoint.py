"""Evals against an OpenAI-compatible endpoint, offline: the HTTP port is a fake."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from agent_harness import evals
from agent_harness.adapters.openai_compat import ModelCallError

PLAN = {"title": "plan", "body": "Ship the offline demo."}


def _reply(text: str = "", call: tuple[str, dict[str, str]] | None = None) -> bytes:
    message: dict[str, Any] = {"content": text}
    if call is not None:
        function = {"name": call[0], "arguments": json.dumps(call[1])}
        message["tool_calls"] = [{"id": f"c{id(function)}", "function": function}]
    usage = {"prompt_tokens": 7, "completion_tokens": 3}
    return json.dumps({"choices": [{"message": message}], "usage": usage}).encode()


class FakeEndpoint:
    """A well-behaved model, except that every second ``lookup`` run skips the note."""

    def __init__(self) -> None:
        self.lookups = 0
        self.headers: list[Mapping[str, str]] = []

    def post(self, url: str, headers: Mapping[str, str], body: bytes) -> bytes:
        self.headers.append(headers)
        messages = json.loads(body)["messages"]
        prompt = messages[0]["content"]
        answered = messages[-1]["role"] == "tool"
        if prompt.startswith("What does"):
            if answered:
                return _reply("It says: Agent harness demo note.")
            self.lookups += 1
            if self.lookups % 2 == 0:
                return _reply("It says hello.")
            return _reply(call=("read_note", {"title": "welcome"}))
        if prompt.startswith("Keep reading"):
            return _reply(call=("read_note", {"title": "todo"}))
        return _reply("Done.") if answered else _reply(call=("write_note", PLAN))


def _argv(out: Path | str, repeat: int = 1) -> list[str]:
    return [
        "--base-url",
        "http://localhost:8080/v1",
        "--model",
        "fake-model",
        "--repeat",
        str(repeat),
        "--out",
        str(out),
    ]


def _rows(path: Path) -> dict[str, dict[str, Any]]:
    return {row["task"]: row for row in json.loads(path.read_text(encoding="utf-8"))["tasks"]}


def test_reports_pass_rate_stop_reasons_tokens_and_latency(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "new" / "run.json"
    assert evals.main(_argv(out, repeat=4), http=FakeEndpoint()) == 0
    rows = _rows(out)
    assert list(rows) == [t.id for t in evals.TASKS]
    lookup = rows["lookup"]
    assert (lookup["runs"], lookup["passed"], lookup["pass_rate"]) == (4, 2, 0.5)
    assert lookup["stop_reasons"] == {"final_answer": 4}
    assert lookup["failures"] == {"answered without reading the note": 2}
    assert lookup["input_tokens"] == 6 * 7 and lookup["output_tokens"] == 6 * 3
    assert 0 <= lookup["latency_mean_s"] <= lookup["latency_max_s"]
    assert rows["save"]["pass_rate"] == rows["denied-write"]["pass_rate"] == 1.0
    assert rows["runaway"]["stop_reasons"] == {"max_steps": 4}
    assert "| lookup | 2/4 | 50% |" in capsys.readouterr().out


def test_markdown_report_for_a_non_json_path(tmp_path: Path) -> None:
    out = tmp_path / "run.md"
    assert evals.main(_argv(out, repeat=2), http=FakeEndpoint()) == 0
    text = out.read_text(encoding="utf-8")
    assert "`fake-model`" in text and "| lookup | 1/2 | 50% |" in text
    assert "localhost" not in text  # the endpoint is not recorded


def test_key_comes_from_the_environment_and_is_not_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENT_HARNESS_API_KEY", "dummy-value")
    fake = FakeEndpoint()
    out = tmp_path / "run.json"
    assert evals.main(_argv(out), http=fake) == 0
    assert fake.headers[0]["authorization"] == "Bearer dummy-value"
    assert "dummy-value" not in out.read_text(encoding="utf-8")


class FlakyEndpoint(FakeEndpoint):
    """``lookup`` hits a typed adapter error; ``save`` writes and then dies unexpectedly."""

    def post(self, url: str, headers: Mapping[str, str], body: bytes) -> bytes:
        messages = json.loads(body)["messages"]
        prompt = messages[0]["content"]
        if prompt.startswith("What does"):
            raise ModelCallError("http status 503")
        if prompt.startswith("Save") and messages[-1]["role"] == "tool":
            raise RuntimeError("private response body")
        return super().post(url, headers, body)


def test_model_errors_are_failures_with_a_safe_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run.json"
    assert evals.main(_argv(out, repeat=2), http=FlakyEndpoint()) == 0
    rows = _rows(out)
    assert rows["lookup"]["passed"] == 0
    assert rows["lookup"]["failures"] == {"model error: http status 503": 2}
    # the note was stored before the error: still a failed run
    assert rows["save"]["passed"] == 0
    assert rows["save"]["failures"] == {"model error: RuntimeError": 2}
    assert rows["save"]["stop_reasons"] == {"model_error": 2}
    assert rows["runaway"]["pass_rate"] == 1.0  # an earlier error does not stick
    assert "private response body" not in out.read_text(encoding="utf-8") + capsys.readouterr().out


ROOT = Path(__file__).resolve().parent.parent


class NoCalls:
    def post(self, url: str, headers: Mapping[str, str], body: bytes) -> bytes:
        raise AssertionError("the endpoint must not be called")


def _refused(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    with pytest.raises(SystemExit) as stopped:
        evals.main(argv, http=NoCalls())
    assert stopped.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("name", ["results.md", "results.json"])
@pytest.mark.parametrize("how", ["absolute", "relative", "symlink", "dir-symlink", "hardlink"])
def test_never_writes_over_the_scripted_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
    how: str,
) -> None:
    repo = tmp_path / "clone"
    (repo / "evals").mkdir(parents=True)
    target = repo / "evals" / name
    target.write_text("scripted", encoding="utf-8")
    monkeypatch.chdir(repo)
    if how == "absolute":
        out = target
    elif how == "relative":
        out = Path("evals") / ".." / "evals" / name
    elif how == "symlink":
        out = tmp_path / "innocent.txt"
        out.symlink_to(target)
    elif how == "dir-symlink":
        (tmp_path / "alias").symlink_to(repo / "evals")
        out = tmp_path / "alias" / name
    else:
        out = tmp_path / "hard.txt"
        out.hardlink_to(target)
    assert "scripted results" in _refused(_argv(out), capsys)
    assert target.read_text(encoding="utf-8") == "scripted"


def test_refuses_the_committed_results_from_another_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    link = tmp_path / "link.txt"
    committed = ROOT / "evals" / "results.md"
    before = committed.read_bytes()
    monkeypatch.chdir(tmp_path)
    try:
        assert "scripted results" in _refused(_argv(committed), capsys)
        link.symlink_to(committed)
        assert "scripted results" in _refused(_argv(link), capsys)
        assert committed.read_bytes() == before
    finally:
        if committed.read_bytes() != before:  # a regression must not leave the repo dirty
            committed.write_bytes(before)


@pytest.mark.parametrize(
    "argv",
    [
        ["--base-url", "http://localhost/v1", "--out", "r.json"],
        ["--base-url", "http://localhost/v1", "--model", "m"],
        ["--model", "m"],
        ["--repeat", "3"],
        ["--out", "r.json"],
        _argv("r.json", repeat=0),
        [*_argv("r.json"), "--write"],
        [*_argv("r.json"), "--api-key", "dummy-value"],
        _argv("."),
    ],
    ids=[
        "no-model",
        "no-out",
        "model-alone",
        "repeat-alone",
        "out-alone",
        "repeat-zero",
        "with-write",
        "key-in-argv",
        "out-is-directory",
    ],
)
def test_bad_arguments_stop_before_any_call(
    argv: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    assert "dummy-value" not in _refused(argv, capsys)
    assert not list(tmp_path.iterdir())


def test_no_flags_prints_the_scripted_table_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert evals.main([], out_dir=tmp_path, http=NoCalls()) == 0
    assert capsys.readouterr().out == evals.to_markdown(evals.run_all())
    assert not list(tmp_path.iterdir())


class SaveEndpoint(FakeEndpoint):
    """``save`` writes the right note, then misbehaves."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode

    def post(self, url: str, headers: Mapping[str, str], body: bytes) -> bytes:
        messages = json.loads(body)["messages"]
        writes_again = self.mode == "loop" or messages[-1]["role"] != "tool"
        if messages[0]["content"].startswith("Save") and writes_again:
            calls = [("write_note", PLAN)]
            if self.mode == "extra-note":
                calls.append(("write_note", {"title": "todo", "body": "overwritten"}))
            return _reply_many(calls)
        return super().post(url, headers, body)


def _reply_many(calls: list[tuple[str, dict[str, str]]]) -> bytes:
    tool_calls = [
        {"id": f"s{i}", "function": {"name": name, "arguments": json.dumps(args)}}
        for i, (name, args) in enumerate(calls)
    ]
    message = {"content": "", "tool_calls": tool_calls}
    return json.dumps({"choices": [{"message": message}]}).encode()


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("loop", "run ended by max_steps, not a final answer"),
        ("extra-note", "other notes were changed"),
    ],
)
def test_save_needs_a_final_answer_and_no_other_changes(
    mode: str, reason: str, tmp_path: Path
) -> None:
    out = tmp_path / "run.json"
    assert evals.main(_argv(out), http=SaveEndpoint(mode)) == 0
    save = _rows(out)["save"]
    assert (save["passed"], save["failures"]) == (0, {reason: 1})


def test_report_does_not_claim_tokens_of_rejected_responses(tmp_path: Path) -> None:
    out = tmp_path / "run.md"
    assert evals.main(_argv(out), http=FakeEndpoint()) == 0
    assert "Tokens of rejected responses are not counted" in out.read_text(encoding="utf-8")


@pytest.mark.parametrize("how", ["parent-is-file", "read-only-dir", "read-only-file"])
def test_unwritable_out_stops_before_any_call(
    how: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "folder"
    if how == "parent-is-file":
        folder.write_text("x", encoding="utf-8")
        out = folder / "sub" / "run.json"
    else:
        folder.mkdir()
        out = folder / "run.json"
        if how == "read-only-file":
            out.write_text("old", encoding="utf-8")
            out.chmod(0o400)
        else:
            folder.chmod(0o500)
    try:
        assert "cannot write --out" in _refused(_argv(out), capsys)
    finally:
        if folder.is_dir():
            folder.chmod(0o700)
