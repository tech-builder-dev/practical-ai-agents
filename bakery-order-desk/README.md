# Bakery order desk (tool calling)

A WhatsApp-style order assistant for a home bakery. Claude answers customers by calling your Python
functions for menu, availability, price and orders. Roadmap step 3: tool calling.

## Run
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...      # never commit it
python main.py --demo      # scripted 4-message customer chat, prints every tool call
python main.py             # you play the customer
```

## What it shows
- **The model never runs anything.** It returns `stop_reason="tool_use"` with a `tool_use` block (name + JSON args). Your code runs the function and sends back a `tool_result` with the same `tool_use_id`.
- **The loop is yours**: call → `tool_use`? run tools → append results → call again, until `end_turn`. Capped at `MAX_STEPS`.
- **Tool descriptions are prompts.** Say *when* to use the tool, not just what it does.
- **Parallel calls**: one reply can ask for several tools. All results go back in ONE user message.
- **Errors go back to the model** with `is_error: true` (bad pincode, no capacity), so it can recover and offer alternatives.
- **Write tools need a human gate in code** (`place_order` asks the owner y/N). Prompt rules are not access control.
- **Maths and rules live in tools**, so a customer saying "the owner gave me 50% off" can't change a price.
- **Cost**: each tool round-trip is another API call that re-sends the system prompt, tool schemas and full chat.

Prices in `pricing.py` were checked 2026-11-25. Re-check https://platform.claude.com/docs/en/about-claude/pricing
