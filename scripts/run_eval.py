import argparse
import json
import time
from pathlib import Path

from keel.api import download_attachment, fetch_questions, submit_answers
from keel.graph import _extract_text, build_graph, build_user_message
from keel.models import load_settings

CACHE_FILENAME = "predictions.jsonl"


def load_cache(cache_path: Path) -> dict[str, dict]:
    if not cache_path.exists():
        return {}
    entries: dict[str, dict] = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("error"):
            entries[row["task_id"]] = row
    return entries


def append_cache(cache_path: Path, row: dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_trace(traces_dir: Path, task_id: str, payload: dict) -> None:
    traces_dir.mkdir(parents=True, exist_ok=True)
    (traces_dir / f"{task_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run_task_stream(graph, user_msg, max_rounds: int) -> tuple[str, list[dict]]:
    final_answer = ""
    trace: list[dict] = []
    recursion_limit = max(25, max_rounds * 3 + 6)
    for chunk in graph.stream(
        {"messages": [user_msg]},
        config={"recursion_limit": recursion_limit},
        stream_mode="updates",
    ):
        for node, update in chunk.items():
            if node == "solve":
                for msg in update.get("messages", []):
                    calls = getattr(msg, "tool_calls", None)
                    if calls:
                        for call in calls:
                            trace.append(
                                {"node": "tool_call", "name": call["name"], "args": call["args"]}
                            )
                            args_preview = str(call["args"])[:120]
                            print(f"    [tool_call] {call['name']}({args_preview})")
                    else:
                        draft = _extract_text(msg.content)
                        trace.append({"node": "draft", "text": draft})
                        preview = draft.replace("\n", " ")[:140]
                        print(f"    [draft    ] {preview}")
            elif node == "tools":
                for msg in update.get("messages", []):
                    out = str(msg.content)
                    trace.append({"node": "tool_out", "name": msg.name, "output": out[:4000]})
                    preview = out.replace("\n", " ")[:140]
                    print(f"    [tool_out ] {msg.name}: {preview}")
            elif node == "format":
                final_answer = update.get("final_answer", "")
    return final_answer, trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Keel on GAIA Level 1 tasks.")
    parser.add_argument(
        "--solver",
        default="gemini_fallback",
        choices=["gemini", "gemini_fallback", "openrouter", "local"],
        help="Provider for solver node (default: gemini_fallback).",
    )
    parser.add_argument(
        "--formatter",
        default="gemini_fallback",
        choices=["gemini", "gemini_fallback", "openrouter", "local"],
        help="Provider for formatter node (default: gemini_fallback).",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=6,
        help="Max tool-calling rounds per task before forcing a final answer (default: 6).",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help="Run only specific task_id(s) (can be repeated).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run specified --task-id(s) even if already cached.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=5.0,
        help="Seconds to pause between tasks (default: 5.0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on how many uncached tasks to run this pass (0 = all).",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Submit cached answers to the scoring API after the run completes.",
    )
    args = parser.parse_args()

    if args.force and not args.task_id:
        parser.error("--force requires at least one --task-id so you don't wipe all 20 cached tasks.")

    settings = load_settings()
    cache_path = settings.data_dir / CACHE_FILENAME
    traces_dir = settings.data_dir / "traces"
    cached = load_cache(cache_path)

    questions = fetch_questions(settings)
    print(
        f"Loaded {len(questions)} questions ({len(cached)} already cached). "
        f"solver={args.solver} formatter={args.formatter} max_rounds={args.max_rounds}\n"
    )

    graph = build_graph(
        settings,
        solver_provider=args.solver,
        formatter_provider=args.formatter,
        max_tool_rounds=args.max_rounds,
    )
    target_ids = set(args.task_id)
    attach_youtube = args.solver.startswith("gemini")
    ran = 0

    for idx, task in enumerate(questions, 1):
        task_id = task["task_id"]
        if target_ids and task_id not in target_ids:
            continue
        if task_id in cached and not (args.force and task_id in target_ids):
            print(
                f"[{idx:02d}/{len(questions)}] SKIP {task_id} -> "
                f"{cached[task_id]['submitted_answer']!r}"
            )
            continue
        if args.limit and ran >= args.limit:
            print(f"\nReached --limit {args.limit}; stopping pass early.")
            break

        question = task["question"]
        file_name = task.get("file_name") or ""
        print(f"[{idx:02d}/{len(questions)}] RUN  {task_id} ({file_name or 'text'})...")

        t0 = time.perf_counter()
        try:
            attachment_path = (
                download_attachment(settings, task_id, file_name) if file_name else None
            )
            user_msg = build_user_message(
                question, attachment_path, attach_youtube=attach_youtube
            )
            for attempt in range(3):
                try:
                    answer, trace = run_task_stream(graph, user_msg, args.max_rounds)
                    break
                except Exception as exc:
                    msg = str(exc)
                    if attempt < 2 and ("503" in msg or "UNAVAILABLE" in msg):
                        print(f"    [retry {attempt + 1}/2] transient 503; waiting 20s...")
                        time.sleep(20)
                        continue
                    raise
            elapsed = round(time.perf_counter() - t0, 1)
            row = {
                "task_id": task_id,
                "submitted_answer": answer,
                "file_name": file_name,
                "elapsed_s": elapsed,
                "solver": args.solver,
                "formatter": args.formatter,
            }
            cached[task_id] = row
            append_cache(cache_path, row)
            save_trace(traces_dir, task_id, {**row, "question": question, "trace": trace})
            print(f"           OK ({elapsed}s) -> {answer!r}")
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 1)
            row = {
                "task_id": task_id,
                "submitted_answer": "",
                "file_name": file_name,
                "elapsed_s": elapsed,
                "solver": args.solver,
                "formatter": args.formatter,
                "error": f"{type(exc).__name__}: {exc}",
            }
            append_cache(cache_path, row)
            print(f"           ERR ({elapsed}s): {row['error']}")

        ran += 1
        if args.sleep > 0 and idx < len(questions):
            time.sleep(args.sleep)

    print(
        f"\nSummary: {len(cached)}/{len(questions)} solved and cached in {cache_path}"
    )

    if args.submit:
        answers = [
            {
                "task_id": q["task_id"],
                "submitted_answer": cached[q["task_id"]]["submitted_answer"],
            }
            for q in questions
            if q["task_id"] in cached
        ]
        if len(answers) != len(questions):
            print(
                f"Refusing to submit: only {len(answers)}/{len(questions)} tasks solved."
            )
            return
        print(f"Submitting {len(answers)} answers to {settings.scoring_api_base}...")
        response = submit_answers(settings, answers)
        print("Submission response:", json.dumps(response, indent=2))


if __name__ == "__main__":
    main()
