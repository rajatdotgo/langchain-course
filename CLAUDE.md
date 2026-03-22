# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A LangChain learning project using Python 3.13 and `uv` for package management. Each project branch (`project/hello-world`, `project/rag-gist`, `project/search-agent`, etc.) contains a standalone exercise from a LangChain/LangGraph course.

## Commands

- **Install dependencies:** `uv sync`
- **Run scripts:** `uv run python <script>.py` (e.g., `uv run python ingestion.py`)
- **Format code:** `uv run black .` and `uv run isort .`


## Environment Variables

A `.env` file (loaded via `python-dotenv`) is required for external service keys:
- `PINECONE_API_KEY` / `INDEX_NAME` — Pinecone vector database
- `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` — LangSmith observability

LLM auth is handled separately by `liteLLM_auth.py` and does **not** use `.env`.

## Architecture (RAG Gist branch)

The `project/rag-gist` branch implements a RAG pipeline:

1. **Ingestion** (`ingestion.py`): Loads `mediumblog1.txt` → splits into 1000-char chunks via `CharacterTextSplitter` → embeds with `OpenAIEmbeddings` → stores in Pinecone (`PineconeVectorStore`)
2. **Retrieval/Query**: (to be implemented) Queries the Pinecone index and passes context to an LLM for answering

Key dependencies: `langchain`, `langchain-pinecone`, `langchain-litellm`, `langchainhub`
