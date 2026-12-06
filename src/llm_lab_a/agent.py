"""The agent loop: ask the model, run the tools it requests, send the results back, repeat."""

import asyncio
import os
from collections.abc import Callable
from typing import Any

from llm_lab_a.llm import LLMClient, get_client
from llm_lab_a.tools import TOOLS, run_tool_use

MAX_TURNS = 8
TRACE_CHARS = 120


def resolve_max_turns(explicit: int | None = None) -> int:
    """An explicit argument wins, then LAB_MAX_TURNS, then the default of 8."""
    if explicit is not None:
        source, raw = "max_turns", explicit
    else:
        source, raw = "LAB_MAX_TURNS", os.environ.get("LAB_MAX_TURNS", "").strip() or MAX_TURNS
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"{source} must be a whole number >= 1, got {raw!r}")
    return value


class MaxTurnsExceeded(RuntimeError):
    """The model was still asking for tools when the turn limit was reached."""


def run_agent(
    question: str,
    client: LLMClient | None = None,
    max_turns: int | None = None,
    log: Callable[[str], None] = print,
) -> str:
    """Answer a question, letting the model use tools. One turn is one model call."""
    limit = resolve_max_turns(max_turns)  # checked first, so a bad setting costs nothing
    return asyncio.run(_loop(question, client or get_client(), limit, log))


async def _loop(
    question: str, client: LLMClient, max_turns: int, log: Callable[[str], None]
) -> str:
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    for turn in range(1, max_turns + 1):
        response = client.create(messages, TOOLS)
        log(f"turn {turn}: stop_reason={response.stop_reason}")
        text = "".join(block.text for block in response.content if block.type == "text")

        if response.stop_reason != "tool_use":
            if response.stop_reason == "end_turn":
                return text
            return f"Stopped early (stop_reason={response.stop_reason}). {text}".strip()
        if turn == max_turns:
            break  # no turn left to send results in, so do not run the tools

        calls = [block for block in response.content if block.type == "tool_use"]
        for call in calls:
            log(f"  call   {call.name}({call.input})")
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(_run_tool(call)) for call in calls]
        results = [task.result() for task in tasks]  # same order as the requests
        for call, result in zip(calls, results, strict=True):
            status = "error " if result["is_error"] else "result"
            log(f"  {status} {call.name}: {result['content'][:TRACE_CHARS]}")

        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": results})  # all results in one message

    raise MaxTurnsExceeded(
        f"Stopped after {max_turns} turn(s): the model was still asking for tools."
    )


async def _run_tool(call: Any) -> dict[str, Any]:
    """Run one tool in a thread. It must not raise: that would cancel its sibling tasks."""
    try:
        return await asyncio.to_thread(run_tool_use, call)
    except Exception as exc:
        return {
            "type": "tool_result",
            "tool_use_id": call.id,
            "content": f"tool failed: {type(exc).__name__}: {exc}",
            "is_error": True,
        }
