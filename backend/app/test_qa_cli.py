from app.qa import answer_question

if __name__ == "__main__":
    q = "Where is add_url_rule implemented?"
    result = answer_question(q, top_k=6)
    print("\n=== ANSWER ===\n")
    print(result["answer"])
    print("\n=== SOURCES (paths) ===")
    for s in result["sources"]:
        print(f"{s['sid']}: {s['path']} (L{s['start_line']}-L{s['end_line']})")

