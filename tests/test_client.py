from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llm_lab_a import live, llm
from llm_lab_a.client import ask
from llm_lab_a.llm import LiveClient, MockClient, get_client


def _write_env(text: str = "LAB_API_KEY=test-key\nLAB_MODEL=claude-haiku-5-5\n") -> None:
    llm.ENV_PATH.write_text(text, encoding="utf-8")  # a temp file, see conftest.py


def _fake_response(*texts: str) -> SimpleNamespace:
    blocks = [SimpleNamespace(type="text", text=t) for t in texts]
    return SimpleNamespace(content=blocks, usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def test_get_client_is_mock_without_lab_live() -> None:
    _write_env()

    with patch("llm_lab_a.llm.dotenv_values") as read_env:
        assert isinstance(get_client(), MockClient)

    read_env.assert_not_called()


def test_get_client_is_mock_with_lab_live_but_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_LIVE", "1")
    monkeypatch.setenv("LAB_API_KEY", "from-shell-is-ignored")

    assert isinstance(get_client(), MockClient)


def test_lab_live_in_env_file_does_not_enable_live() -> None:
    _write_env("LAB_LIVE=1\nLAB_API_KEY=test-key\n")

    assert isinstance(get_client(), MockClient)


def test_mock_is_deterministic_and_ask_uses_it() -> None:
    assert ask("hello") == ask("hello") == MockClient().complete("hello")
    assert ask("hello") != ask("goodbye")


def test_live_client_caps_tokens_disables_thinking_and_records_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_env()
    monkeypatch.setenv("LAB_LIVE", "1")

    with patch("anthropic.Anthropic") as sdk:
        sdk.return_value.messages.create.return_value = _fake_response("foo", "bar")
        client = get_client()
        assert isinstance(client, LiveClient)
        assert client.complete("x", max_tokens=9999) == "foobar"

    sdk.return_value.messages.create.assert_called_once_with(
        model="claude-haiku-5-5",
        max_tokens=512,
        messages=[{"role": "user", "content": "x"}],
        thinking={"type": "disabled"},
    )
    assert client.guard.totals().total == pytest.approx((10 * 0.10 + 5 * 0.50) / 1_000_000)
    assert "LAB_API_KEY" not in llm.os.environ


def test_system_flag_reaches_the_api(monkeypatch: pytest.MonkeyPatch) -> None:
    _write_env()
    # live.main() sets this itself; setting it here first makes monkeypatch restore it afterwards.
    monkeypatch.setenv("LAB_LIVE", "1")

    with patch("anthropic.Anthropic") as sdk:
        sdk.return_value.messages.create.return_value = _fake_response("ok")
        assert live.main(["--system", "Be brief.", "say", "hi"]) == 0

    sent = sdk.return_value.messages.create.call_args.kwargs
    assert sent["system"] == "Be brief."
    assert sent["messages"] == [{"role": "user", "content": "say hi"}]


@pytest.mark.parametrize(("status", "still_counted"), [(400, False), (500, True), (None, True)])
def test_failed_call_stays_counted_unless_rejected(status: int | None, still_counted: bool) -> None:
    error = RuntimeError("boom")
    error.status_code = status

    with patch("anthropic.Anthropic") as sdk:
        sdk.return_value.messages.create.side_effect = error
        client = LiveClient("test-key", "claude-haiku-5-5")
        with pytest.raises(RuntimeError, match="boom"):
            client.complete("x")

    assert (client.guard.totals().total > 0) is still_counted
