import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "precommit_check.py"
spec = importlib.util.spec_from_file_location("precommit_check", SCRIPT)
precommit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(precommit)


@pytest.mark.parametrize(
    ("path", "content", "blocked"),
    [
        (".env", b"", True),
        ("sub/.env.local", b"", True),
        (".env.example", b"LAB_API_KEY=", False),
        ("notes.txt", b"key: sk-" + b"ant-abc", True),
        ("main.py", b"print('hi')", False),
    ],
)
def test_precommit_rules(path: str, content: bytes, blocked: bool) -> None:
    assert bool(precommit.problems(path, content)) is blocked
