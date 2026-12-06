# llm-lab-a

A small Python lab for experimenting with the Anthropic Messages API.
Everything is mocked by default; only a deliberate live run spends API credit.

## Setup

Requires Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
git config core.hooksPath .githooks   # secret-blocking pre-commit hook
cp .env.example .env                  # then fill in LAB_API_KEY
```

## Test and lint ($0)

```bash
pytest
ruff check .
```

## Live runs (spend real credit)

```bash
make live                             # or: python -m llm_lab_a.live "your prompt"
python -m llm_lab_a.live --agent --turns 4 "your question"   # model may use the tools
pytest --live                         # also runs tests marked @pytest.mark.live
```

Do not set `LAB_LIVE` in your shell: the commands above set it for their own process.

`LAB_API_KEY` is read only from `./.env`. The settings below, except `LAB_MODEL`, are read
only from the process environment.

| Setting | Default |
|---|---|
| `LAB_MODEL` | none, required for live runs (`.env` or environment) |
| `LAB_ALLOW_MODELS` | empty; only `claude-haiku-5-5` is allowed (comma-separated additions) |
| `LAB_MAX_TOKENS` | 512 |
| `LAB_MAX_TURNS` | 8; the most model calls one agent run may make (a whole number, 1 or more) |
| `LAB_CAP_RUN_USD` | 0.05 |
| `LAB_CAP_DAY_USD` | 0.50 (UTC day) |
| `LAB_CAP_TOTAL_USD` | 5.00 |

Spend is recorded in `.lab_cost_ledger.json`. Deleting it resets the daily and total caps.
These caps are a local guard; also set a spend limit on the API account itself.
