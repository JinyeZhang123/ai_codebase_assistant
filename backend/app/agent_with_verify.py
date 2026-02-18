from app.agent_patch import generate_plan_and_diff
from app.apply_patch import extract_diff, apply_diff_to_repo
from app.verify import run_pytest


def run_agent_with_verify(change_request: str, repo_name: str):
    result = generate_plan_and_diff(change_request)
    diff = extract_diff(result["raw"])
    apply_diff_to_repo(diff, repo_name=repo_name)

    verify_result = run_pytest(repo_name)

    return {
        "agent_output": result["raw"],
        "verify": verify_result,
    }

