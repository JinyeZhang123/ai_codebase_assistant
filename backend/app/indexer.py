from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Dict, Tuple

import chromadb
from chromadb.config import Settings
from openai import OpenAI

from app.settings import REPO_DIR, INDEX_DIR

# ========= 可调参数（先别纠结，默认就很好用） =========
EXCLUDE_DIRS = {
    ".git", ".github", "__pycache__", ".venv", "venv",
    "dist", "build", ".tox", ".mypy_cache", ".pytest_cache",
    "node_modules"
}

# 只索引这些后缀（Flask 主要是 Python；你也可以后面加 .md 做文档问答）
ALLOWED_SUFFIX = {".py"}

CHUNK_MAX_CHARS = 3200    # 每块最大字符数（先用字符切分，足够稳）
CHUNK_OVERLAP = 300       # 重叠，提升检索稳定性

COLLECTION_NAME = "code_chunks"


def iter_source_files(repo_path: Path) -> Iterable[Path]:
    for p in repo_path.rglob("*"):
        if not p.is_file():
            continue
        if any(part in EXCLUDE_DIRS for part in p.parts):
            continue
        if p.suffix.lower() not in ALLOWED_SUFFIX:
            continue
        # 跳过过大的文件（可选，防止超慢）
        if p.stat().st_size > 1_200_000:  # ~1.2MB
            continue
        if "docs" in p.parts:
            continue
        yield p


def read_text_file(path: Path) -> str:
    # 尽量宽容地读（repo 里可能有不同编码）
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, max_chars: int, overlap: int) -> List[Tuple[int, int, str]]:
    """
    返回 (start_char, end_char, chunk_text)
    """
    chunks = []
    n = len(text)
    if n == 0:
        return chunks

    start = 0
    while start < n:
        end = min(start + max_chars, n)
        chunk = text[start:end]
        chunks.append((start, end, chunk))
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


def estimate_line_range(text: str, start_char: int, end_char: int) -> Tuple[int, int]:
    """
    用字符位置粗略估计行号范围（够用，后面想更精确再优化）
    """
    prefix = text[:start_char]
    chunk = text[start_char:end_char]
    start_line = prefix.count("\n") + 1
    end_line = start_line + chunk.count("\n")
    return start_line, end_line


def build_index(repo_name: str) -> None:
    repo_path = REPO_DIR / repo_name
    if not repo_path.exists():
        raise FileNotFoundError(f"Repo not found: {repo_path}")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=api_key)

    # Chroma 持久化
    chroma_client = chromadb.PersistentClient(
        path=str(INDEX_DIR),
        settings=Settings(anonymized_telemetry=False),
    )

    # 先删除旧的 collection（如果存在），确保每次重建索引
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"repo": repo_name}
    )

    # 为了避免重复写入：简单判断如果已有数据就提示（你也可以实现更细粒度去重）
    existing_count = collection.count()
    if existing_count > 0:
        print(f"[INFO] Collection already has {existing_count} items. (You can clear index if needed.)")

    ids: List[str] = []
    docs: List[str] = []
    metas: List[Dict] = []

    print(f"[INFO] Scanning files in: {repo_path}")
    file_count = 0
    chunk_count = 0

    for fp in iter_source_files(repo_path):
        file_count += 1
        text = read_text_file(fp)
        rel_path = str(fp.relative_to(repo_path))

        for i, (s, e, chunk) in enumerate(chunk_text(text, CHUNK_MAX_CHARS, CHUNK_OVERLAP)):
            start_line, end_line = estimate_line_range(text, s, e)
            chunk_id = f"{repo_name}::{rel_path}::{i}"
            ids.append(chunk_id)
            docs.append(chunk)
            metas.append({
                "repo": repo_name,
                "path": rel_path,
                "chunk_index": i,
                "start_line": start_line,
                "end_line": end_line,
            })
            chunk_count += 1

            # 分批写入，避免一次性太大
            if len(ids) >= 128:
                _add_batch(collection, client, ids, docs, metas)
                ids, docs, metas = [], [], []

    # 写入剩余
    if ids:
        _add_batch(collection, client, ids, docs, metas)

    print(f"[DONE] Indexed repo={repo_name}, files={file_count}, chunks={chunk_count}")
    print(f"[INFO] Chroma path: {INDEX_DIR}")
    print(f"[INFO] Collection count: {collection.count()}")


def _add_batch(collection, client: OpenAI, ids, docs, metas) -> None:
    # OpenAI embedding（先用 text-embedding-3-small，便宜好用）
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=docs
    )
    vectors = [d.embedding for d in resp.data]

    collection.add(
        ids=ids,
        documents=docs,
        metadatas=metas,
        embeddings=vectors
    )
    print(f"[INFO] Added batch: {len(ids)}")


if __name__ == "__main__":
    # 你 clone 的 repo 文件夹名如果是 flask，就保持 flask
    build_index("flask")

