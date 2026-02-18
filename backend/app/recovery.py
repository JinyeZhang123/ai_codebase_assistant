from openai import OpenAI
import os

DEFAULT_MODEL = "gpt-4o-mini"

RECOVERY_PROMPT = (
    "You are fixing a failed code change.\n"
    "The previous patch caused test failures.\n"
    "Given the original change request and test output, "
    "generate a minimal corrective unified diff.\n"
    "Do NOT introduce new behavior beyond the request."
)


def recover_patch(change_request: str, test_output: str) -> str:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    resp = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": RECOVERY_PROMPT},
            {"role": "user", "content": f"""
Original request:
{change_request}

Test output:
{test_output}

Output ONLY a unified diff in ```diff``` format.
"""}
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content

