
import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
REPO_DIR = DATA_DIR / "repos"
INDEX_DIR = DATA_DIR / "index"
LOG_DIR = DATA_DIR / "logs"

for d in [REPO_DIR, INDEX_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Agent Configuration
DEFAULT_LLM_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"

