"""Claude API list prices in USD per million tokens (MTok).

Verified 2026-11-25 against https://platform.claude.com/docs/en/about-claude/pricing
Prices change. Re-check that page before you trust a number here.
"""

# model id: (input $/MTok, output $/MTok)
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),   # prompts up to 100K tokens; $0.50 / $2.50 above that
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Cost of one request. Thinking tokens are already inside output_tokens."""
    if model == "claude-haiku-5-5" and input_tokens > 100_000:
        in_price, out_price = 0.50, 2.50
    else:
        in_price, out_price = PRICES[model]
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000
