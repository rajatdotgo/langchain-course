# LangChain Course

A hands-on LangChain learning project exploring AI agents, tool calling, and search capabilities.

## Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) package manager
- Access to FICO's internal LiteLLM proxy (`https://llm.ai.fico.com/`)

## Setup

```bash
uv sync
```

LLM calls are routed through FICO's LiteLLM proxy. Auth tokens are generated dynamically by `~/.claude/fico/fico-api-key-helper` (wrapped by `liteLLM_auth.py`). No `.env` file or manual API keys needed.

## Project Structure

```
├── liteLLM_auth.py                          # Auth helper for FICO's LiteLLM proxy
├── 1_agent_loop_langchain_tool_calling.py   # Agent loop using LangChain .bind_tools()
├── pyproject.toml                           # Project dependencies
└── CLAUDE.md                                # Claude Code instructions
```

## Implementations

### 1. Agent Loop with LangChain Tool Calling

**File:** `1_agent_loop_langchain_tool_calling.py`

A shopping assistant agent that demonstrates LangChain's `.bind_tools()` approach to tool calling. The agent uses an iterative loop to:

- Look up product prices from a catalog (`get_product_price`)
- Apply tiered discounts to prices (`apply_discount`)

The agent follows strict rules to always use tools rather than guessing prices or calculating discounts on its own.

**Run:**
```bash
uv run python 1_agent_loop_langchain_tool_calling.py
```

## Commands

| Command | Description |
|---------|-------------|
| `uv sync` | Install dependencies |
| `uv run python <script>.py` | Run a script |
| `uv run black .` | Format code |
| `uv run isort .` | Sort imports |

## Dependencies

- **langchain** - LLM framework for agents and tool calling
- **langchain-litellm** - LiteLLM integration for LangChain
- **python-dotenv** - Environment variable loading
- **black** / **isort** - Code formatting