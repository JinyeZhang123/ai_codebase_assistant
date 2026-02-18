from __future__ import annotations

import os
from typing import List, Dict, Any
from openai import OpenAI

from app.retrieve import search_code

DEFAULT_LLM_MODEL = "gpt-4o-mini"


def _format_evidence(hits: List[Dict[str, Any]]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        header = f"[S{i}] {h['path']} (L{h['start_line']}-L{h['end_line']})"
        snippet = h["text"].strip()
        blocks.append(f"{header}\n{snippet}")
    return "\n\n---\n\n".join(blocks)


def answer_question(query: str, top_k: int = 6, model: str = DEFAULT_LLM_MODEL) -> Dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=api_key)

    hits = search_code(query, top_k=top_k)
    evidence = _format_evidence(hits)

    system = (
        "You are a senior software engineer assistant. "
        "Answer ONLY using the provided Sources. "
        "If the answer is not supported by Sources, say you don't know.\n"
        "You MUST cite sources using [S#] after each claim. "
        "Prefer concise, accurate explanations."
        "Relationship / Call flow"
    )

    user = (
        f"Question:\n{query}\n\n"
        f"Sources:\n{evidence}\n\n"
        "Now answer the question with citations like [S1], [S2]."
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
    )

    return {
        "query": query,
        "answer": resp.choices[0].message.content,
        "sources": [
            {"sid": f"S{i+1}", "path": h["path"], "start_line": h["start_line"], "end_line": h["end_line"], "id": h["id"]}
            for i, h in enumerate(hits)
        ],
    }

