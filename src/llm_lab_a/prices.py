"""Model prices in USD per million tokens.

Last checked: 2026-12-04 (Anthropic first-party API list prices, from a reference cached
2026-11-03). Re-check the pricing page before trusting these for new spend.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float
    # Higher rates for prompts above `long_prompt_over` input tokens, where a model has them.
    long_prompt_over: int | None = None
    long_input_per_mtok: float = 0.0
    long_output_per_mtok: float = 0.0


PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(0.10, 0.50, 100_000, 0.50, 2.50),
    "claude-sonnet-5-5": Price(2.00, 10.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Cost of one call. Raises KeyError for a model with no listed price."""
    price = PRICES[model]
    input_rate, output_rate = price.input_per_mtok, price.output_per_mtok
    if price.long_prompt_over is not None and input_tokens > price.long_prompt_over:
        input_rate, output_rate = price.long_input_per_mtok, price.long_output_per_mtok
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
