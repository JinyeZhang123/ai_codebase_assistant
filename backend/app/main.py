"""
AI Codebase Assistant - FastAPI Server
Refactored with Async and LangGraph Agent (No Redis)
"""
from __future__ import annotations

import os
import asyncio
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# LangChain / Agent
from langchain_core.messages import HumanMessage
from app.agent import app_graph

# Legacy / Utils
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from app.retrieve import search_code
from app.ingest import clone_repo
from app.indexer import build_index


app = FastAPI(
    title="AI Codebase Assistant",
    description="Agent-based code search and Q&A system (LangGraph)",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========== Models ==========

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

class SourceItem(BaseModel):
    sid: str
    path: str
    start_line: int
    end_line: int
    id: str

class QAResponse(BaseModel):
    query: str
    answer: str
    sources: List[SourceItem]

class CloneRequest(BaseModel):
    repo_url: str

class IndexRequest(BaseModel):
    repo_name: str


# ========== API Endpoints ==========

@app.get("/")
async def root():
    return {
        "status": "ok",
        "service": "AI Codebase Assistant",
        "version": "2.0.0",
        "mode": "Agent + Async (No Cache)"
    }


@app.post("/search", response_model=List[SearchResult])
async def search(request: SearchRequest):
    """
    Semantic code search (Async wrapper)
    """
    loop = asyncio.get_running_loop()
    try:
        # Run blocking search in thread pool
        results = await loop.run_in_executor(
            None, 
            lambda: search_code(request.query, top_k=request.top_k)
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask", response_model=QAResponse)
async def ask(request: QARequest):
    """
    Ask a question using LangGraph Agent
    """
    try:
        # Input state: just the user message
        inputs = {"messages": [HumanMessage(content=request.question)]}
        
        # Invoke graph asynchronously
        result_state = await app_graph.ainvoke(inputs)
        
        # Extract answer from the last message (AIMessage)
        final_msg = result_state["messages"][-1]
        answer_text = final_msg.content
        
        # Extract sources from state (we stored 'docs' in retrieve_node)
        # Note: 'docs' is a list of dicts from retrieve.py
        raw_docs = result_state.get("docs", [])
        sources = []
        for i, doc in enumerate(raw_docs):
            sources.append(SourceItem(
                sid=f"S{i+1}",
                path=doc.get("path", ""),
                start_line=doc.get("start_line", 0),
                end_line=doc.get("end_line", 0),
                id=doc.get("id", "")
            ))
            
        return QAResponse(
            query=request.question,
            answer=answer_text,
            sources=sources
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/clone")
async def clone(request: CloneRequest):
    """
    Clone a git repository (Async wrapper)
    """
    loop = asyncio.get_running_loop()
    try:
        path = await loop.run_in_executor(None, lambda: clone_repo(request.repo_url))
        return {"status": "success", "path": str(path)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/index")
async def index(request: IndexRequest):
    """
    Build vector index (Async wrapper)
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not set")
    
    loop = asyncio.get_running_loop()
    try:
        # build_index is heavy, ideally run in background task (Celery/RQ)
        # For now, thread pool prevents blocking the main loop
        await loop.run_in_executor(None, lambda: build_index(request.repo_name))
        return {"status": "success", "repo": request.repo_name}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Repository '{request.repo_name}' not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "openai_key_set": bool(os.getenv("OPENAI_API_KEY"))
    }
