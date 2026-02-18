from git import Repo
from pathlib import Path
from app.settings import REPO_DIR


def clone_repo(repo_url: str) -> Path:
    repo_name = repo_url.rstrip("/").split("/")[-1]
    local_path = REPO_DIR / repo_name

    if local_path.exists():
        return local_path

    Repo.clone_from(repo_url, local_path)
    return local_path


if __name__ == "__main__":
    path = clone_repo("https://github.com/pallets/flask")
    print(f"Repo cloned to: {path}")

