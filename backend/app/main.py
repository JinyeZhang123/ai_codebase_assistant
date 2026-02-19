"""
AI Codebase Assistant - FastAPI Server
Chat Interface Backend (Context Aware)
"""
from __future__ import annotations

import os
import asyncio
from typing import List, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# LangChain / Agent
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from app.agent import app_graph

# Legacy / Utils
try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except Exception:
    pass

from app.retrieve import search_code
from app.ingest import clone_repo
from app.indexer import build_index


app = FastAPI(
    title="AI Codebase Assistant",
    description="Agent-based code search and Q&A system (Chat Interface)",
    version="2.1.0"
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

class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    top_k: int = 6

class SourceItem(BaseModel):
    sid: str
    path: str
    start_line: int
    end_line: int
    id: str

class ChatResponse(BaseModel):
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
        "version": "2.1.0",
        "mode": "Chat Agent"
    }


@app.post("/search", response_model=List[SearchResult])
async def search(request: SearchRequest):
    """
    Semantic code search (Async wrapper)
    """
    loop = asyncio.get_running_loop()
    try:
        results = await loop.run_in_executor(
            None, 
            lambda: search_code(request.query, top_k=request.top_k)
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with the codebase (Context Aware)
    Accepts full conversation history
    """
    try:
        # 1. Convert frontend messages to LangChain messages
        lc_messages: List[BaseMessage] = []
        for msg in request.messages:
            if msg.role == "user":
                lc_messages.append(HumanMessage(content=msg.content))
            elif msg.role == "assistant":
                lc_messages.append(AIMessage(content=msg.content))
        
        # 2. Invoke Agent with history
        inputs = {"messages": lc_messages}
        result_state = await app_graph.ainvoke(inputs)
        
        # 3. Extract answer
        final_msg = result_state["messages"][-1]
        answer_text = final_msg.content
        
        # 4. Extract sources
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
            
        return ChatResponse(
            answer=answer_text,
            sources=sources
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/clone")
async def clone(request: CloneRequest):
    loop = asyncio.get_running_loop()
    try:
        path = await loop.run_in_executor(None, lambda: clone_repo(request.repo_url))
        return {"status": "success", "path": str(path)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/index")
async def index(request: IndexRequest):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not set")
    loop = asyncio.get_running_loop()
    try:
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
