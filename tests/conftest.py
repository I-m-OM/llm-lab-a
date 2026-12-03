import socket

import pytest

from llm_lab_a import budget, llm


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--live", action="store_true", help="run @pytest.mark.live tests (spends real credit)"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--live"):
        return
    skip = pytest.mark.skip(reason="live test: pass --live to run it")
    for item in items:
        if item.get_closest_marker("live"):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolate(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Keep ordinary tests away from the shell settings, ./.env, the real ledger and the network."""
    if request.node.get_closest_marker("live") and request.config.getoption("--live"):
        monkeypatch.setenv("LAB_LIVE", "1")
        return

    for name in (
        "LAB_LIVE",
        "LAB_API_KEY",
        "LAB_MODEL",
        "LAB_ALLOW_MODELS",
        "LAB_MAX_TOKENS",
        *budget.DEFAULT_CAPS,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(budget, "LEDGER_PATH", tmp_path / "ledger.json")

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access in a mocked test")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)


def pytest_terminal_summary(terminalreporter, config: pytest.Config) -> None:
    if config.getoption("--live"):
        terminalreporter.write_line(f"Spend: {budget.BudgetGuard().totals()}")
