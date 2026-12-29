import time
from keel.api import download_attachment, fetch_random_question
from keel.graph import build_graph, build_user_message
from keel.models import load_settings


def main() -> None:
    settings = load_settings()
    task = fetch_random_question(settings)
    task_id = task["task_id"]
    question = task["question"]
    file_name = task.get("file_name") or ""

    print(f"Task ID : {task_id}")
    print(f"File    : {file_name or '(none)'}")
    print(f"Question: {question}\n")

    attachment_path = None
    if file_name:
        attachment_path = download_attachment(settings, task_id, file_name)
        print(f"Downloaded attachment to: {attachment_path}\n")

    graph = build_graph(settings)
    t0 = time.perf_counter()
    result = graph.invoke(
        {"messages": [build_user_message(question, attachment_path)]},
        config={"recursion_limit": 15},
    )
    elapsed = time.perf_counter() - t0

    print("--- Trace ---")
    for msg in result["messages"]:
        if getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                print(f"  [tool_call] {call['name']}({call['args']})")
        elif msg.type == "tool":
            preview = str(msg.content).replace("\n", " ")[:160]
            print(f"  [tool_out ] {msg.name}: {preview}")

    print(f"\nFinal answer ({elapsed:.1f}s): {result['final_answer']!r}")


if __name__ == "__main__":
    main()
