import json
from types import SimpleNamespace

import pytest

from llm_lab_a.tools import (
    FUNCTIONS,
    NOTES_DIR,
    TOOLS,
    CalculatorError,
    calculate,
    run_tool_use,
    search_notes,
)

MALICIOUS = "__import__('os').system('ls')"


def _model_asks_for(name: str, tool_input: dict) -> SimpleNamespace:
    """A mocked `tool_use` block, shaped like the one in a real model reply."""
    return SimpleNamespace(type="tool_use", id="toolu_test", name=name, input=tool_input)


def test_every_tool_has_a_schema_and_description() -> None:
    assert {tool["name"] for tool in TOOLS} == set(FUNCTIONS)
    for tool in TOOLS:
        schema = tool["input_schema"]
        assert schema["type"] == "object"
        assert set(schema["required"]) <= set(schema["properties"])
        assert 3 <= tool["description"].count(". ") + 1 <= 4


def test_there_are_ten_notes() -> None:
    assert len(list(NOTES_DIR.glob("*.md"))) == 10


def test_search_notes_finds_the_right_file() -> None:
    assert search_notes("SOURDOUGH")[0]["file"] == "sourdough.md"
    assert search_notes("starter salt")[0]["file"] == "sourdough.md"
    assert search_notes("zeppelin") == []


def test_search_notes_rejects_an_empty_query() -> None:
    with pytest.raises(ValueError):
        search_notes("   ")


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("2*(3+4)", 14), ("-7 // 2", -4), ("7 % 4", 3), ("2**10", 1024), ("1/4", 0.25)],
)
def test_calculate(expression: str, expected: float) -> None:
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        MALICIOUS,
        "os.system('ls')",
        "open('.env')",
        "().__class__",
        "x + 1",
        "'a' * 10",
        "[1, 2]",
        "True + 1",
        "1 << 100",
        "2**9999999",
        "9**9**9",
        "(2**999) * (2**999)",
        "10.0**1000",
        "(-8)**(1/3)",
        "1/0",
        "2 +",
        "1+" * 200 + "1",
    ],
)
def test_calculate_rejects(expression: str) -> None:
    with pytest.raises(CalculatorError):
        calculate(expression)


def test_model_word_count_request_gets_a_result() -> None:
    result = run_tool_use(_model_asks_for("word_count", {"path": "api-costs.md"}))

    assert result == {
        "type": "tool_result",
        "tool_use_id": "toolu_test",
        "content": "39",
        "is_error": False,
    }


def test_model_calculate_request_gets_a_result() -> None:
    result = run_tool_use(_model_asks_for("calculate", {"expression": "2*(3+4)"}))

    assert result == {
        "type": "tool_result",
        "tool_use_id": "toolu_test",
        "content": "14",
        "is_error": False,
    }


def test_model_search_request_returns_json() -> None:
    result = run_tool_use(_model_asks_for("search_notes", {"query": "sourdough"}))

    assert json.loads(result["content"])[0]["file"] == "sourdough.md"


@pytest.mark.parametrize(
    ("name", "tool_input"),
    [
        ("word_count", {"path": "../.env"}),
        ("word_count", {"path": "../README.md"}),
        ("word_count", {"path": str(NOTES_DIR / "sourdough.md")}),
        ("word_count", {"path": "sourdough.md\x00"}),
        ("word_count", {"path": "nonexistent.md"}),
        ("word_count", {}),
        ("word_count", {"path": "sourdough.md", "extra": "x"}),
    ],
)
def test_bad_word_count_requests_become_error_results(name: str, tool_input: dict) -> None:
    result = run_tool_use(_model_asks_for(name, tool_input))

    assert result["is_error"] is True
    assert result["tool_use_id"] == "toolu_test"


@pytest.mark.parametrize(
    ("name", "tool_input"),
    [
        ("calculate", {"expression": MALICIOUS}),
        ("calculate", {"expression": 5}),
        ("calculate", {}),
        ("calculate", {"expression": "1", "extra": "x"}),
        ("delete_everything", {}),
    ],
)
def test_bad_model_requests_become_error_results(name: str, tool_input: dict) -> None:
    result = run_tool_use(_model_asks_for(name, tool_input))

    assert result["is_error"] is True
    assert result["tool_use_id"] == "toolu_test"
