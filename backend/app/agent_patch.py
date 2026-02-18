from __future__ import annotations

import os
from typing import Dict, Any, List
from openai import OpenAI

from app.retrieve import search_code

DEFAULT_LLM_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "You are a senior software engineer acting as an autonomous code change agent.\n"
    "You will be given a change request and relevant source code snippets.\n"
    "You MUST produce:\n"
    "1) A concise PLAN (bullet points)\n"
    "2) A UNIFIED DIFF (git-style) that applies cleanly to the provided workspace.\n\n"
    "Rules:\n"
    "- Base your changes ONLY on the provided Sources.\n"
    "- If you are unsure, say so and propose a minimal safe change.\n"
    "- The diff must include file paths relative to repo root.\n"
    "- Do NOT include explanations inside the diff.\n"
    "- IMPORTANT: Include at least 5-7 lines of UNCHANGED context before and after changes.\n"
    "- Do NOT rely on line numbers - use enough context so the patch can be applied by content matching.\n"
)


def _format_sources(hits: List[Dict[str, Any]]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        blocks.append(
            f"[S{i}] {h['path']} (L{h['start_line']}-L{h['end_line']})\n{h['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_plan_and_diff(
    change_request: str,
    top_k: int = 8,
    model: str = DEFAULT_LLM_MODEL,
) -> Dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=api_key)

    hits = search_code(change_request, top_k=top_k)
    sources = _format_sources(hits)

    user_prompt = (
        f"Change request:\n{change_request}\n\n"
        f"Sources:\n{sources}\n\n"
        "Output format:\n"
        "PLAN:\n"
        "- ...\n\n"
        "DIFF:\n"
        "```diff\n"
        "diff --git a/path/to/file.py b/path/to/file.py\n"
        "--- a/path/to/file.py\n"
        "+++ b/path/to/file.py\n"
        "@@ -10,6 +10,8 @@ context line\n"
        " unchanged line (SPACE prefix)\n"
        " unchanged line (SPACE prefix)\n"
        "+added line (PLUS prefix)\n"
        " unchanged line (SPACE prefix)\n"
        "```\n\n"
        "CRITICAL: Every line in the diff hunk must start with a prefix:\n"
        "- Space ' ' for unchanged context lines\n"
        "- Plus '+' for added lines\n"
        "- Minus '-' for removed lines\n"
    )

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    content = resp.choices[0].message.content
    return {
        "request": change_request,
        "raw": content,
        "sources": [
            {"path": h["path"], "start_line": h["start_line"], "end_line": h["end_line"]}
            for h in hits
        ],
    }

