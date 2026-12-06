"""LAB_MAX_TURNS: default 8, an explicit argument wins, bad values are rejected."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llm_lab_a import live, llm
from llm_lab_a.agent import MaxTurnsExceeded, run_agent


def _tool_turn() -> SimpleNamespace:
    call = SimpleNamespace(type="tool_use", id="a", name="calculate", input={"expression": "1+1"})
    usage = SimpleNamespace(input_tokens=10, output_tokens=5)
    return SimpleNamespace(stop_reason="tool_use", content=[call], usage=usage)


class NeverFinishes:
    """A fake model that always asks for another tool call, and counts how often it is asked."""

    def __init__(self) -> None:
        self.calls = 0

    def create(self, messages: list[dict], tools: list[dict], max_tokens=None) -> SimpleNamespace:
        self.calls += 1
        return _tool_turn()


def test_default_is_eight_turns() -> None:
    model = NeverFinishes()

    with pytest.raises(MaxTurnsExceeded, match="after 8 turn"):
        run_agent("q", client=model)

    assert model.calls == 8


def test_environment_variable_sets_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Set after the modules were imported, so the value has to be read when the agent runs.
    monkeypatch.setenv("LAB_MAX_TURNS", "3")
    model = NeverFinishes()

    with pytest.raises(MaxTurnsExceeded, match="after 3 turn"):
        run_agent("q", client=model)

    assert model.calls == 3


def test_explicit_argument_beats_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_MAX_TURNS", "3")
    model = NeverFinishes()

    with pytest.raises(MaxTurnsExceeded, match="after 2 turn"):
        run_agent("q", client=model, max_turns=2)

    assert model.calls == 2


@pytest.mark.parametrize("value", ["0", "-1", "abc", "2.5"])
def test_bad_environment_value_is_rejected_before_any_model_call(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("LAB_MAX_TURNS", value)
    model = NeverFinishes()

    with pytest.raises(ValueError, match="LAB_MAX_TURNS"):
        run_agent("q", client=model)

    assert model.calls == 0


@pytest.mark.parametrize("value", [0, -1])
def test_bad_explicit_value_is_rejected_before_any_model_call(value: int) -> None:
    model = NeverFinishes()

    with pytest.raises(ValueError):
        run_agent("q", client=model, max_turns=value)

    assert model.calls == 0


def test_turns_flag_limits_a_live_agent_run(monkeypatch: pytest.MonkeyPatch) -> None:
    llm.ENV_PATH.write_text("LAB_API_KEY=test-key\nLAB_MODEL=claude-haiku-5-5\n", encoding="utf-8")
    # live.main() sets this itself; setting it here first makes monkeypatch restore it afterwards.
    monkeypatch.setenv("LAB_LIVE", "1")

    with patch("anthropic.Anthropic") as sdk:
        sdk.return_value.messages.create.side_effect = [_tool_turn() for _ in range(8)]
        exit_code = live.main(["--agent", "--turns", "2", "q"])

    assert exit_code == 2  # MaxTurnsExceeded
    assert sdk.return_value.messages.create.call_count == 2


@pytest.mark.parametrize("value", ["0", "-3", "abc"])
def test_turns_flag_rejects_bad_values(value: str) -> None:
    with pytest.raises(SystemExit):
        live.main(["--agent", "--turns", value, "q"])
