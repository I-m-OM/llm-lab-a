"""LLM clients. `get_client()` is the only way app code and tests should obtain one."""

import hashlib
import os
from typing import Protocol

from dotenv import dotenv_values

from llm_lab_a import budget

ENV_PATH = budget.PROJECT_ROOT / ".env"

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


class MockClient:
    """Offline client: the same prompt always gets the same reply, at $0."""

    def complete(
        self, prompt: str, max_tokens: int | None = None, system: str | None = None
    ) -> str:
        digest = hashlib.sha256(((system or "") + prompt).encode("utf-8")).hexdigest()[:8]
        return f"[mock reply {digest}]"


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
        limit = budget.capped_max_tokens(max_tokens)
        # The system prompt is billed as input, so it must be part of the estimate.
        input_estimate = budget.estimate_input_tokens((system or "") + prompt)
        entry = self.guard.reserve(self.model, input_estimate, limit)
        request = {
            "model": self.model,
            "max_tokens": limit,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            request["system"] = system  # a top-level field, not a message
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
        return "".join(block.text for block in response.content if block.type == "text")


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
