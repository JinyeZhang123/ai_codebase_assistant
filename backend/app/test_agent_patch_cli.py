from app.agent_patch import generate_plan_and_diff
from app.apply_patch import extract_diff, apply_diff_to_repo

if __name__ == "__main__":
    change = (
        "Add a short docstring to Flask.add_url_rule explaining "
        "that it registers a URL rule on the application."
    )

    result = generate_plan_and_diff(change)
    print("\n=== AGENT OUTPUT ===\n")
    print(result["raw"])

    diff = extract_diff(result["raw"])
    print("\n=== APPLYING DIFF ===\n")
    apply_diff_to_repo(diff, repo_name="flask_work")

    print("✅ Diff applied to flask_work")

