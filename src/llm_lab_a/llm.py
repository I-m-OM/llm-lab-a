"""LLM clients. `get_client()` is the only way app code and tests should obtain one."""

import hashlib
import json
import os
from types import SimpleNamespace
from typing import Any, Protocol

from dotenv import dotenv_values

from llm_lab_a import budget

ENV_PATH = budget.PROJECT_ROOT / ".env"

# Room for the instructions the API adds itself when tools are sent.
TOOL_OVERHEAD_TOKENS = 1000

# The "thinking off" setting differs by model: Sonnet 5.5 rejects "disabled".
THINKING_OFF = {
    "claude-haiku-5-5": {"type": "disabled"},
    "claude-sonnet-5-5": {"type": "between_tools"},
}


class LLMClient(Protocol):
    def complete(
        self, prompt: str, max_tokens: int | None = None, system: str | None = None
    ) -> str:
        """Send one user prompt, with an optional system prompt, and return the text reply."""
        ...

    def create(self, messages: list[dict], tools: list[dict], max_tokens: int | None = None) -> Any:
        """Send a conversation with tools; return a reply with `stop_reason` and `content`."""
        ...


class MockClient:
    """Offline client: the same prompt always gets the same reply, at $0."""

    def complete(
        self, prompt: str, max_tokens: int | None = None, system: str | None = None
    ) -> str:
        digest = hashlib.sha256(((system or "") + prompt).encode("utf-8")).hexdigest()[:8]
        return f"[mock reply {digest}]"

    def create(self, messages: list[dict], tools: list[dict], max_tokens: int | None = None) -> Any:
        """A canned two-turn script: ask for two tools, then answer. The question is ignored."""
        if isinstance(messages[-1]["content"], str):
            calls = [
                ("search_notes", {"query": "sourdough"}),
                ("calculate", {"expression": "2*(3+4)"}),
            ]
            blocks = [
                SimpleNamespace(type="tool_use", id=f"toolu_mock_{i}", name=name, input=args)
                for i, (name, args) in enumerate(calls)
            ]
            return SimpleNamespace(stop_reason="tool_use", content=blocks)
        text = f"[mock answer after {len(messages[-1]['content'])} tool results]"
        return SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)]
        )


class LiveClient:
    """Calls the real API. Every request goes through the budget guard."""

    def __init__(self, api_key: str, model: str, guard: budget.BudgetGuard | None = None) -> None:
        budget.check_model(model)
        from anthropic import Anthropic  # imported only on the live path

        self.model = model
        self.guard = guard or budget.BudgetGuard()
        # No automatic retries: each attempt must pass the budget guard.
        # Explicit base_url: an ANTHROPIC_BASE_URL in the shell must not redirect this key.
        self._sdk = Anthropic(api_key=api_key, base_url="https://api.anthropic.com", max_retries=0)

    def complete(
        self, prompt: str, max_tokens: int | None = None, system: str | None = None
    ) -> str:
        # The system prompt is billed as input, so it must be part of the estimate.
        input_estimate = budget.estimate_input_tokens((system or "") + prompt)
        request: dict[str, Any] = {"messages": [{"role": "user", "content": prompt}]}
        if system:
            request["system"] = system  # a top-level field, not a message
        response = self._send(request, input_estimate, max_tokens)
        return "".join(block.text for block in response.content if block.type == "text")

    def create(self, messages: list[dict], tools: list[dict], max_tokens: int | None = None) -> Any:
        # The whole conversation and the tool schemas are billed again on every turn.
        sent = json.dumps([messages, tools], default=_to_json)
        input_estimate = budget.estimate_input_tokens(sent) + TOOL_OVERHEAD_TOKENS
        return self._send({"messages": messages, "tools": tools}, input_estimate, max_tokens)

    def _send(self, request: dict[str, Any], input_estimate: int, max_tokens: int | None) -> Any:
        """Every live request goes through here: reserve, send, then record actual usage."""
        limit = budget.capped_max_tokens(max_tokens)
        entry = self.guard.reserve(self.model, input_estimate, limit)
        request = {"model": self.model, "max_tokens": limit, **request}
        if self.model in THINKING_OFF:
            request["thinking"] = THINKING_OFF[self.model]
        try:
            response = self._sdk.messages.create(**request)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status is not None and 400 <= status < 500:
                self.guard.release(entry)
            # Otherwise the request may have been billed, so the estimate stays.
            raise
        usage = response.usage
        input_tokens = (
            usage.input_tokens
            + (getattr(usage, "cache_creation_input_tokens", None) or 0)
            + (getattr(usage, "cache_read_input_tokens", None) or 0)
        )
        self.guard.settle(entry, input_tokens, usage.output_tokens)
        return response


def _to_json(block: Any) -> Any:
    """Content blocks from the SDK are objects; turn them into data to measure their size."""
    return block.model_dump() if hasattr(block, "model_dump") else vars(block)


def get_client() -> LLMClient:
    """Return MockClient unless LAB_LIVE=1 is set and ./.env holds LAB_API_KEY."""
    if os.environ.get("LAB_LIVE") != "1":
        return MockClient()

    # Live path only. dotenv_values returns a dict and leaves os.environ untouched.
    settings = dotenv_values(ENV_PATH)
    api_key = (settings.get("LAB_API_KEY") or "").strip()
    if not api_key:
        return MockClient()

    model = (os.environ.get("LAB_MODEL") or settings.get("LAB_MODEL") or "").strip()
    if not model:
        raise RuntimeError("LAB_MODEL is not set (in ./.env or the environment).")
    return LiveClient(api_key=api_key, model=model)
