"""The one explicit live command: `python -m llm_lab_a.live ["prompt"]` (or `make live`)."""

import os
import sys

from llm_lab_a.budget import BudgetExceeded, BudgetGuard, ModelNotAllowed
from llm_lab_a.llm import MockClient, get_client

DEFAULT_PROMPT = "Reply with one short sentence confirming you are reachable."


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    prompt = " ".join(args) or DEFAULT_PROMPT
    os.environ["LAB_LIVE"] = "1"  # this process only; the parent shell is unaffected

    guard = BudgetGuard()
    try:
        client = get_client()
        if isinstance(client, MockClient):
            print("No LAB_API_KEY in ./.env, so nothing was sent.", file=sys.stderr)
            return 1
        print(client.complete(prompt))
        return 0
    except (BudgetExceeded, ModelNotAllowed) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        try:
            print(f"Spend: {guard.totals()}")
        except BudgetExceeded as exc:
            print(f"Spend unknown: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
