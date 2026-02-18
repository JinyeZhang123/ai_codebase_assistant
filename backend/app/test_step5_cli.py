from app.agent_with_verify import run_agent_with_verify
from app.recovery import recover_patch
from app.apply_patch import extract_diff, apply_diff_to_repo

if __name__ == "__main__":
    repo = "flask_work"
    change = "Add a short docstring to Flask.add_url_rule explaining its purpose."

    result = run_agent_with_verify(change, repo)

    print("=== VERIFY RESULT ===")
    print(result["verify"])

    if not result["verify"]["success"]:
        print("Tests failed, attempting recovery...")
        recovery = recover_patch(
            change_request=change,
            test_output=result["verify"]["stdout"] + result["verify"]["stderr"]
        )
        diff = extract_diff(recovery)
        apply_diff_to_repo(diff, repo)
        print("Recovery patch applied")

