import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llm_lab_a import tools
from llm_lab_a.agent import MaxTurnsExceeded, run_agent
from llm_lab_a.llm import LiveClient


def _use(call_id: str, name: str, tool_input: dict) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=tool_input)


def _tool_turn(*calls: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(stop_reason="tool_use", content=list(calls))


def _final(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    block = SimpleNamespace(type="text", text=text)
    return SimpleNamespace(stop_reason=stop_reason, content=[block])


class ScriptedModel:
    """A fake model that replays fixed replies and remembers what it was sent."""

    def __init__(self, *replies: SimpleNamespace) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def create(self, messages: list[dict], tools: list[dict], max_tokens=None) -> SimpleNamespace:
        self.seen.append(list(messages))
        return self.replies.pop(0)


def _two_calculations() -> SimpleNamespace:
    return _tool_turn(
        _use("a", "calculate", {"expression": "1+1"}),
        _use("b", "calculate", {"expression": "2+2"}),
    )


def test_two_tool_calls_in_one_turn() -> None:
    model = ScriptedModel(_two_calculations(), _final("done"))

    assert run_agent("q", client=model) == "done"

    question, assistant, results = model.seen[1]
    assert question == {"role": "user", "content": "q"}
    assert assistant["role"] == "assistant"
    assert results["role"] == "user"
    assert [(r["tool_use_id"], r["content"]) for r in results["content"]] == [
        ("a", "2"),
        ("b", "4"),
    ]


def test_failing_tool_becomes_an_error_result(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(query: str) -> None:
        raise RuntimeError("disk on fire")

    monkeypatch.setitem(tools.FUNCTIONS, "search_notes", explode)
    model = ScriptedModel(
        _tool_turn(
            _use("bad", "search_notes", {"query": "x"}),
            _use("good", "calculate", {"expression": "1+1"}),
        ),
        _final("recovered"),
    )

    assert run_agent("q", client=model) == "recovered"

    bad, good = model.seen[1][-1]["content"]
    assert bad["is_error"] is True
    assert "disk on fire" in bad["content"]
    assert good == {"type": "tool_result", "tool_use_id": "good", "content": "2", "is_error": False}


def test_two_one_second_tools_run_concurrently(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(expression: str) -> str:
        time.sleep(1)
        return expression

    monkeypatch.setitem(tools.FUNCTIONS, "calculate", slow)
    model = ScriptedModel(_two_calculations(), _final("done"))

    start = time.perf_counter()
    run_agent("q", client=model)
    elapsed = time.perf_counter() - start

    assert 0.9 <= elapsed < 1.8


@pytest.mark.parametrize("max_turns", [1, 8])
def test_max_turns_stops_a_model_that_never_finishes(max_turns: int) -> None:
    model = ScriptedModel(*[_two_calculations() for _ in range(max_turns)])

    with pytest.raises(MaxTurnsExceeded, match=f"after {max_turns} turn"):
        run_agent("q", client=model, max_turns=max_turns)

    assert len(model.seen) == max_turns


def test_other_stop_reasons_end_the_loop() -> None:
    model = ScriptedModel(_final("partial", stop_reason="max_tokens"))

    assert run_agent("q", client=model) == "Stopped early (stop_reason=max_tokens). partial"


def test_default_mock_client_runs_both_tools_and_prints_a_trace() -> None:
    trace: list[str] = []

    answer = run_agent("q", log=trace.append)

    assert answer == "[mock answer after 2 tool results]"
    assert any("search_notes" in line for line in trace)
    assert any("calculate" in line for line in trace)


def test_live_agent_turns_all_go_through_the_budget_guard() -> None:
    first = _two_calculations()
    second = _final("done")
    first.usage = second.usage = SimpleNamespace(input_tokens=100, output_tokens=20)

    with patch("anthropic.Anthropic") as sdk:
        sdk.return_value.messages.create.side_effect = [first, second]
        client = LiveClient("test-key", "claude-haiku-5-5")
        assert run_agent("q", client=client) == "done"

    sent = sdk.return_value.messages.create.call_args.kwargs
    assert sent["tools"] == tools.TOOLS
    assert sent["max_tokens"] == 512
    assert client.guard.totals().total == pytest.approx(2 * (100 * 0.10 + 20 * 0.50) / 1_000_000)
