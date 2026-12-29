import tomllib
from pathlib import Path


def test_core_install_depends_only_on_jsonschema() -> None:
    text = (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")

    assert tomllib.loads(text)["project"]["dependencies"] == ["jsonschema>=4.22"]
