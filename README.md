# LangChain Course

A LangChain learning project that builds a ReAct search agent using LangGraph. The agent uses Claude (via FICO's internal LiteLLM proxy) and Tavily Search to answer questions by searching the web.

## Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) package manager
- Access to FICO's LiteLLM proxy (`https://llm.ai.fico.com/`)
- FICO API key helper installed at `~/.claude/fico/fico-api-key-helper`
- Tavily API key (set `TAVILY_API_KEY` in `.env`)

## Setup

```bash
uv sync
```

Create a `.env` file with your Tavily API key:

```
TAVILY_API_KEY=your-key-here
```

## Usage

```bash
uv run python main.py
```

This runs a LangGraph agent that:
1. Takes a user query
2. Uses Claude Sonnet via LiteLLM to reason about the query
3. Calls Tavily Search to find relevant information
4. Returns a synthesized answer

## Project Structure

```
main.py           - Agent setup and execution
liteLLM_auth.py   - Auth token generation via API key helper
pyproject.toml    - Project dependencies and metadata
```

## Development

```bash
uv run black .     # Format code
uv run isort .     # Sort imports
```
