"""The one explicit live command.

Usage: python -m llm_lab_a.live [--system TEXT | --agent [--turns N]] ["prompt"]
"""

import argparse
import os
import sys

from llm_lab_a.agent import MaxTurnsExceeded, run_agent
from llm_lab_a.budget import BudgetExceeded, BudgetGuard, ModelNotAllowed
from llm_lab_a.llm import MockClient, get_client

DEFAULT_PROMPT = "Reply with one short sentence confirming you are reachable."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m llm_lab_a.live")
    parser.add_argument("prompt", nargs="*", help="the user prompt")
    parser.add_argument("--system", help="optional system prompt")
    parser.add_argument("--agent", action="store_true", help="let the model use the tools")
    parser.add_argument("--turns", type=int, help="maximum number of turns for the agent")
    args = parser.parse_args(argv)  # argv=None means: read sys.argv[1:]
    if args.agent and args.system:
        parser.error("--system is not supported with --agent")
    if args.turns is not None and not args.agent:
        parser.error("--turns needs --agent")
    if args.turns is not None and args.turns < 1:
        parser.error("--turns must be at least 1")
    prompt = " ".join(args.prompt) or DEFAULT_PROMPT
    os.environ["LAB_LIVE"] = "1"  # this process only; the parent shell is unaffected

    guard = BudgetGuard()
    try:
        client = get_client()
        if isinstance(client, MockClient):
            print("No LAB_API_KEY in ./.env, so nothing was sent.", file=sys.stderr)
            return 1
        if args.agent:
            print(run_agent(prompt, client=client, max_turns=args.turns))
        else:
            print(client.complete(prompt, system=args.system))
        return 0
    except (BudgetExceeded, ModelNotAllowed, MaxTurnsExceeded, ValueError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        try:
            print(f"Spend: {guard.totals()}")
        except BudgetExceeded as exc:
            print(f"Spend unknown: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
