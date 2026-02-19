from __future__ import annotations

import os
from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings
from openai import OpenAI
from rank_bm25 import BM25Okapi

from app.settings import INDEX_DIR

COLLECTION_NAME = "code_chunks"


def get_collection():
    chroma_client = chromadb.PersistentClient(
        path=str(INDEX_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    return chroma_client.get_or_create_collection(name=COLLECTION_NAME)


def get_embedding(text: str) -> List[float]:
    """使用 OpenAI embedding 模型生成向量"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    
    client = OpenAI(api_key=api_key)
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=[text]
    )
    return resp.data[0].embedding


def search_code(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    语义检索 + BM25 Rerank (重排序)
    1. 向量召回 Top 20
    2. BM25 重排序取 Top K
    """
    col = get_collection()
    
    # 1. 向量召回 (Retrieve Top 20)
    recall_k = max(20, top_k * 3)
    query_embedding = get_embedding(query)
    
    res = col.query(
        query_embeddings=[query_embedding],
        n_results=recall_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    ids = res.get("ids", [[]])[0]
    
    if not docs:
        return []

    # 构造初步结果列表
    candidates = []
    for doc, meta, _id in zip(docs, metas, ids):
        candidates.append({
            "id": _id,
            "path": meta.get("path"),
            "start_line": meta.get("start_line"),
            "end_line": meta.get("end_line"),
            "text": doc,
            "score": 0.0 # 待计算
        })

    # 2. BM25 Rerank (重排序)
    # 对召回的文档构建临时索引
    tokenized_docs = [doc.split() for doc in docs]
    bm25 = BM25Okapi(tokenized_docs)
    
    tokenized_query = query.split()
    bm25_scores = bm25.get_scores(tokenized_query)
    
    # 更新分数并排序
    for i, candidate in enumerate(candidates):
        candidate["score"] = bm25_scores[i]
    
    # 按分数降序排列
    candidates.sort(key=lambda x: x["score"], reverse=True)
    
    # 返回 Top K
    return candidates[:top_k]
