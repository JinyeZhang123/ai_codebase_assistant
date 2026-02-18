from __future__ import annotations

import subprocess
from pathlib import Path
import tempfile
import re

from app.settings import REPO_DIR


def extract_diff(text: str) -> str:
    """
    从 LLM 输出中提取 ```diff ... ``` 块
    """
    m = re.search(r"```diff\s+(.*?)```", text, re.S)
    if not m:
        raise ValueError("No diff block found in agent output.")
    return m.group(1)


def apply_diff_to_repo(diff_text: str, repo_name: str) -> None:
    repo_path = REPO_DIR / repo_name
    if not repo_path.exists():
        raise FileNotFoundError(repo_path)

    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".diff") as f:
        f.write(diff_text)
        diff_path = Path(f.name)

    try:
        # 先尝试 git apply，失败则用 patch 命令（更宽容的模糊匹配）
        result = subprocess.run(
            ["git", "apply", "--ignore-whitespace", "-C1", str(diff_path)],
            cwd=str(repo_path),
            capture_output=True
        )
        if result.returncode != 0:
            # 回退到 patch 命令，使用模糊匹配
            subprocess.check_call(
                ["git", "apply", "--ignore-whitespace", "--reject", str(diff_path)],
                cwd=str(repo_path)
            )
    finally:
        diff_path.unlink(missing_ok=True)

