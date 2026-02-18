from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, Any

from app.settings import REPO_DIR


def run_pytest(repo_name: str, timeout: int = 300) -> Dict[str, Any]:
    repo_path = REPO_DIR / repo_name
    if not repo_path.exists():
        raise FileNotFoundError(repo_path)

    try:
        proc = subprocess.run(
            ["pytest", "-q"],
            cwd=str(repo_path),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "success": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-4000:],  # 截断，避免太长
            "stderr": proc.stderr[-4000:],
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "returncode": None,
            "stdout": "",
            "stderr": "pytest timed out",
        }

