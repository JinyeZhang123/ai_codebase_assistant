# AI Codebase Assistant

A RAG-based (Retrieval-Augmented Generation) code search and Q&A system that allows you to ask natural language questions about any codebase.

## Features

- **Semantic Code Search**: Find relevant code using natural language queries
- **RAG-based Q&A**: Get accurate answers grounded in actual source code
- **Source Citations**: Every answer includes references to specific files and line numbers
- **Git Integration**: Clone and index any Git repository
- **REST API**: Easy integration with any frontend or tool

## Tech Stack

- **FastAPI** - Modern Python web framework
- **OpenAI** - Embeddings (text-embedding-3-small) + Chat (gpt-4o-mini)
- **ChromaDB** - Vector database for semantic search
- **GitPython** - Repository cloning and management

## Quick Start

### 1. Clone this repository

```bash
git clone https://github.com/yourusername/ai-codebase-assistant.git
cd ai-codebase-assistant/backend
```

### 2. Create virtual environment

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\Activate.ps1
# Linux/Mac
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set environment variables

Create a `.env` file:

```
OPENAI_API_KEY=sk-your-api-key-here
```

### 5. Index a repository

```bash
# Clone a repo
python -m app.ingest

# Build vector index
python -m app.indexer
```

### 6. Start the server

```bash
uvicorn app.main:app --reload
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/search` | POST | Semantic code search |
| `/ask` | POST | Ask a question (RAG) |
| `/clone` | POST | Clone a git repository |
| `/index` | POST | Build vector index |

### Example: Ask a Question

```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "Where is add_url_rule implemented?"}'
```

Response:

```json
{
  "query": "Where is add_url_rule implemented?",
  "answer": "The add_url_rule method is implemented in...",
  "sources": [
    {"sid": "S1", "path": "src/flask/sansio/scaffold.py", "start_line": 368, "end_line": 440}
  ]
}
```

## Project Structure

```
backend/
├── app/
│   ├── main.py          # FastAPI application
│   ├── qa.py            # RAG Q&A logic
│   ├── retrieve.py      # Semantic search
│   ├── indexer.py       # Vector indexing
│   ├── ingest.py        # Git clone
│   └── settings.py      # Configuration
├── data/
│   ├── repos/           # Cloned repositories
│   └── index/           # ChromaDB vector store
├── requirements.txt
└── Procfile             # Deployment config
```

## How It Works

1. **Indexing**: Code files are split into chunks, embedded using OpenAI, and stored in ChromaDB
2. **Search**: User query is embedded and matched against stored vectors
3. **RAG**: Top-K relevant code chunks are sent to GPT along with the question
4. **Answer**: GPT generates an answer with source citations

## Deployment

### Railway

1. Push to GitHub
2. Connect Railway to your repo
3. Add `OPENAI_API_KEY` environment variable
4. Deploy!

## License

MIT

