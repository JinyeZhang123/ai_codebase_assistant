"""
AI Codebase Assistant - FastAPI Server
A RAG-based code search and Q&A system
"""
from __future__ import annotations

import os
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass  # .env file may not exist or have issues

from app.qa import answer_question
from app.retrieve import search_code
from app.ingest import clone_repo
from app.indexer import build_index

app = FastAPI(
    title="AI Codebase Assistant",
    description="RAG-based code search and Q&A system",
    version="1.0.0"
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========== Request/Response Models ==========

class SearchRequest(BaseModel):
    query: str
    top_k: int = 6


class SearchResult(BaseModel):
    id: str
    path: str
    start_line: int
    end_line: int
    text: str
    score: float


class QARequest(BaseModel):
    question: str
    top_k: int = 6


class QAResponse(BaseModel):
    query: str
    answer: str
    sources: list


class CloneRequest(BaseModel):
    repo_url: str


class IndexRequest(BaseModel):
    repo_name: str


# ========== API Endpoints ==========

@app.get("/")
def root():
    """Health check endpoint"""
    return {
        "status": "ok",
        "service": "AI Codebase Assistant",
        "version": "1.0.0"
    }


@app.post("/search", response_model=list[SearchResult])
def search(request: SearchRequest):
    """
    Semantic code search
    Returns top_k most relevant code chunks
    """
    try:
        results = search_code(request.query, top_k=request.top_k)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask", response_model=QAResponse)
def ask(request: QARequest):
    """
    Ask a question about the codebase
    Uses RAG to retrieve relevant code and generate an answer
    """
    try:
        result = answer_question(request.question, top_k=request.top_k)
        return QAResponse(
            query=result["query"],
            answer=result["answer"],
            sources=result["sources"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/clone")
def clone(request: CloneRequest):
    """
    Clone a git repository for indexing
    """
    try:
        path = clone_repo(request.repo_url)
        return {"status": "success", "path": str(path)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/index")
def index(request: IndexRequest):
    """
    Build vector index for a cloned repository
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not set")
    
    try:
        build_index(request.repo_name)
        return {"status": "success", "repo": request.repo_name}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Repository '{request.repo_name}' not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    """Detailed health check"""
    return {
        "status": "healthy",
        "openai_key_set": bool(os.getenv("OPENAI_API_KEY")),
    }

