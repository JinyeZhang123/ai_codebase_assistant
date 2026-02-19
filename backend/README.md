# AI Codebase Assistant (Agentic RAG)

A high-performance, agent-based code search and Q&A system that allows you to ask natural language questions about any codebase.

> **Architecture**: LangChain/LangGraph Agent + Async FastAPI + ChromaDB

## Features

- **Agent Workflow**: Implements a "Retrieve → Read → Summarize" loop using LangGraph for context-aware answers.
- **Traceable Answers**: Every answer includes precise file and line number citations (e.g., `[Source 1] app/main.py (L10-L20)`).
- **High Performance**: 
  - **Async/Await**: Fully asynchronous API handling for high concurrency.
- **Semantic Search**: vector-based code retrieval using OpenAI Embeddings and ChromaDB.

## Tech Stack

- **Framework**: FastAPI (Async)
- **Agent**: LangChain, LangGraph
- **LLM**: OpenAI GPT-4o-mini
- **Vector DB**: ChromaDB
- **Infra**: Docker (optional), Uvicorn

## Quick Start

### 1. Setup

```bash
# Clone
git clone https://github.com/yourusername/ai-codebase-assistant.git
cd ai-codebase-assistant/backend

# Virtual Env
python -m venv .venv
source .venv/bin/activate  # or .\.venv\Scripts\Activate.ps1

# Install
pip install -r requirements.txt
```

### 2. Configure

Create `.env`:

```ini
OPENAI_API_KEY=sk-your-key...
```

### 3. Run

```bash
# Index a repo first
python -m app.indexer

# Start Server
uvicorn app.main:app --reload
```

## API Usage

### Ask a Question (Agent)

```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "How does the agent workflow work?"}'
```

Response:
```json
{
  "answer": "The agent workflow uses LangGraph to...",
  "sources": [
    {"sid": "S1", "path": "app/agent.py", "lines": "10-45"}
  ]
}
```
