from __future__ import annotations

import os
from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings
from openai import OpenAI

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


def search_code(query: str, top_k: int = 6) -> List[Dict[str, Any]]:
    """
    返回 list[ {path, start_line, end_line, text, id, score} ]
    注意：Chroma 的 distances 越小越相似（如果返回 distances）
    """
    col = get_collection()
    
    # 使用 OpenAI embedding 进行查询
    query_embedding = get_embedding(query)
    
    res = col.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    ids = res.get("ids", [[]])[0]

    out = []
    for doc, meta, dist, _id in zip(docs, metas, dists, ids):
        out.append({
            "id": _id,
            "path": meta.get("path"),
            "start_line": meta.get("start_line"),
            "end_line": meta.get("end_line"),
            "text": doc,
            "score": dist,
        })
    return out
