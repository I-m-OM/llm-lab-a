from unittest.mock import patch

import pytest

from llm_lab_a.budget import BudgetExceeded, BudgetGuard, ModelNotAllowed
from llm_lab_a.llm import LiveClient

HAIKU = "claude-haiku-5-5"
# 10,000 input + 1,000 output tokens on Haiku 5.5 costs $0.0015.
CALL = (HAIKU, 10_000, 1_000)


@pytest.mark.parametrize("cap", ["LAB_CAP_RUN_USD", "LAB_CAP_DAY_USD", "LAB_CAP_TOTAL_USD"])
def test_blocks_the_call_that_would_exceed_a_cap(monkeypatch: pytest.MonkeyPatch, cap: str) -> None:
    monkeypatch.setenv(cap, "0.002")
    guard = BudgetGuard()
    guard.reserve(*CALL)

    with pytest.raises(BudgetExceeded, match=cap):
        guard.reserve(*CALL)

    assert guard.totals().total == pytest.approx(0.0015)


def test_blocked_call_never_reaches_the_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_CAP_RUN_USD", "0")

    with patch("anthropic.Anthropic") as sdk:
        with pytest.raises(BudgetExceeded):
            LiveClient("test-key", HAIKU).complete("x")

    sdk.return_value.messages.create.assert_not_called()


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-opus-5-5"])
def test_allowlist_rejects_other_models(model: str) -> None:
    with patch("anthropic.Anthropic") as sdk:
        with pytest.raises(ModelNotAllowed):
            LiveClient("test-key", model)

    sdk.assert_not_called()


def test_allowlist_can_be_extended(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_ALLOW_MODELS", "claude-sonnet-5-5")

    BudgetGuard().reserve("claude-sonnet-5-5", 100, 100)


def test_ledger_persists_across_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_CAP_TOTAL_USD", "0.002")
    first = BudgetGuard(run_id="first")
    first.settle(first.reserve(*CALL), 10_000, 1_000)

    second = BudgetGuard(run_id="second")

    assert second.totals().run == 0
    assert second.totals().total == pytest.approx(0.0015)
    with pytest.raises(BudgetExceeded):
        second.reserve(*CALL)


def test_damaged_ledger_blocks_spending() -> None:
    guard = BudgetGuard()
    guard.path.write_text("not json", encoding="utf-8")

    with pytest.raises(BudgetExceeded, match="unreadable"):
        guard.reserve(*CALL)


@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_nonsense_cap_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("LAB_CAP_RUN_USD", value)

    with pytest.raises(ValueError):
        BudgetGuard().reserve(*CALL)
