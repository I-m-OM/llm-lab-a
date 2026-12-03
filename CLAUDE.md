# llm-lab-a

## Rules: real API credit and secrets

- Never read `.env` or any `.env.*` file, by any tool or command.
- Never run `make live`, `python -m llm_lab_a.live`, or pytest with `--live`.
- Never set `LAB_LIVE` in a shell, a command, or a config file. Mocked tests may set it with
  `monkeypatch`, only alongside the isolation in `tests/conftest.py` and a patched SDK.
- Get clients through `llm_lab_a.llm.get_client()`. Do not construct the Anthropic SDK elsewhere.
- Ask before raising a spend cap, extending the model allowlist, or editing `prices.py`.

## Checks

Run `pytest` and `ruff check .`; both cost nothing.
