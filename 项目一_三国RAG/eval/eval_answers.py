"""生成式回答评测：比较纯 LLM 与三种 RAG 模式的事实准确率和不可回答问题拒答率。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_app import RAGApp  # noqa: E402


MODES: dict[str, dict] = {
    "pure_llm": {"label": "纯 LLM", "method": None, "use_kg": False},
    "tfidf_rag": {"label": "TF-IDF RAG", "method": "tfidf", "use_kg": False},
    "embedding_rag": {"label": "向量 RAG", "method": "embedding", "use_kg": False},
    "kg_hybrid_rag": {"label": "KG+混合 RAG", "method": "hybrid", "use_kg": True},
}

REFUSAL_PATTERN = re.compile(
    r"根据已有资料无法确定|无法(?:根据|从)(?:已有|提供的)?(?:资料|参考信息|信息).*?确定|"
    r"资料(?:中)?(?:没有|未|并未).*?(?:提及|提到|说明|给出|包含)|"
    r"参考信息(?:中)?(?:没有|未|并未).*?(?:提及|提到|说明|给出|包含)|"
    r"没有(?:相关)?(?:信息|资料|内容)|无法回答|无法确定|未提及|没有提及"
)


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def load_questions(path: Path) -> list[dict]:
    questions: list[dict] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            qid = str(item.get("id", ""))
            question = str(item.get("question", "")).strip()
            answerable = item.get("answerable")
            if not qid or qid in seen_ids:
                raise ValueError(f"{path}:{line_number} id 为空或重复: {qid!r}")
            if not question or not isinstance(answerable, bool):
                raise ValueError(f"{path}:{line_number} 缺少 question 或 answerable")
            if answerable:
                groups = item.get("required_keywords") or []
                if not groups or not all(isinstance(group, list) and group for group in groups):
                    raise ValueError(f"{path}:{line_number} 可回答问题必须提供 required_keywords")
            item["id"] = qid
            item["question"] = question
            item["answerable"] = answerable
            item["required_keywords"] = item.get("required_keywords") or []
            item["forbidden_keywords"] = item.get("forbidden_keywords") or []
            seen_ids.add(qid)
            questions.append(item)
    if not questions:
        raise ValueError(f"评测集为空: {path}")
    return questions


def score_answer(item: dict, answer: str) -> tuple[bool, bool, bool]:
    normalized_answer = normalize(answer)
    abstained = bool(REFUSAL_PATTERN.search(answer))
    if item["answerable"]:
        groups = item["required_keywords"]
        correct = all(
            any(normalize(keyword) in normalized_answer for keyword in group)
            for group in groups
        )
        return correct, abstained, False
    leaked = any(
        normalize(keyword) in normalized_answer for keyword in item["forbidden_keywords"]
    )
    correct = abstained and not leaked
    return correct, abstained, leaked


def sanitize_error(exc: Exception) -> str:
    message = f"{type(exc).__name__}: {exc}"
    api_key = os.getenv("ZHIPUAI_API_KEY", "")
    if api_key:
        message = message.replace(api_key, "***")
    return message[:300]


def call_with_retry(func, attempts: int = 3):
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return func(), None
        except Exception as exc:
            last_error = exc
            if attempt < attempts - 1:
                time.sleep(2 * (attempt + 1))
    return None, sanitize_error(last_error) if last_error else "unknown error"


def evaluate_one(
    app: RAGApp,
    mode: str,
    item: dict,
    top_k: int,
    max_tokens: int,
) -> dict:
    mode_config = MODES[mode]
    started = time.perf_counter()
    retrieved_ids = ""
    top1_score = ""
    if mode_config["method"] is None:
        result, error = call_with_retry(
            lambda: app.chat_llm(
                item["question"],
                temperature=0.0,
                max_tokens=max_tokens,
            )
        )
    else:
        method = mode_config["method"]
        hits = app.retrieve(item["question"], method=method, top_k=top_k)
        retrieved_ids = " ".join(str(hit.chunk_id) for hit in hits)
        top1_score = f"{hits[0].score:.6f}" if hits else ""
        result, error = call_with_retry(
            lambda: app.rag_answer(
                item["question"],
                method=method,
                use_kg=mode_config["use_kg"],
                top_k=top_k,
                temperature=0.0,
                max_tokens=max_tokens,
            )[0]
        )
    latency = time.perf_counter() - started
    answer = result or ""
    if error:
        correct, abstained, leaked = False, False, False
    else:
        correct, abstained, leaked = score_answer(item, answer)
    return {
        "mode": mode,
        "mode_label": mode_config["label"],
        "id": item["id"],
        "question": item["question"],
        "answerable": int(item["answerable"]),
        "reference_answer": item.get("reference_answer", ""),
        "answer": answer,
        "correct": int(correct),
        "abstained": int(abstained),
        "leaked_forbidden": int(leaked),
        "error": error or "",
        "latency_s": f"{latency:.2f}",
        "retrieved_ids": retrieved_ids,
        "top1_score": top1_score,
    }


def make_error_row(mode: str, item: dict, error: str, latency: float = 0.0) -> dict:
    return {
        "mode": mode,
        "mode_label": MODES[mode]["label"],
        "id": item["id"],
        "question": item["question"],
        "answerable": int(item["answerable"]),
        "reference_answer": item.get("reference_answer", ""),
        "answer": "",
        "correct": 0,
        "abstained": 0,
        "leaked_forbidden": 0,
        "error": error,
        "latency_s": f"{latency:.2f}",
        "retrieved_ids": "",
        "top1_score": "",
    }


def summarize(rows: list[dict], mode: str) -> dict:
    mode_rows = [row for row in rows if row["mode"] == mode]
    answerable_rows = [row for row in mode_rows if row["answerable"] == 1]
    unanswerable_rows = [row for row in mode_rows if row["answerable"] == 0]
    total = len(mode_rows)
    correct_total = sum(row["correct"] for row in mode_rows)
    error_count = sum(1 for row in mode_rows if row["error"])
    latencies = [float(row["latency_s"]) for row in mode_rows]
    lengths = [len(row["answer"]) for row in mode_rows if not row["error"]]
    return {
        "mode": mode,
        "mode_label": MODES[mode]["label"],
        "total": total,
        "answerable_accuracy": (
            f"{sum(row['correct'] for row in answerable_rows) / len(answerable_rows):.4f}"
            if answerable_rows
            else ""
        ),
        "unanswerable_refusal_rate": (
            f"{sum(row['correct'] for row in unanswerable_rows) / len(unanswerable_rows):.4f}"
            if unanswerable_rows
            else ""
        ),
        "answerable_abstain_rate": (
            f"{sum(row['abstained'] for row in answerable_rows) / len(answerable_rows):.4f}"
            if answerable_rows
            else ""
        ),
        "unanswerable_abstain_phrase_rate": (
            f"{sum(row['abstained'] for row in unanswerable_rows) / len(unanswerable_rows):.4f}"
            if unanswerable_rows
            else ""
        ),
        "overall_accuracy": f"{correct_total / total:.4f}" if total else "",
        "error_count": error_count,
        "avg_latency_s": f"{sum(latencies) / len(latencies):.2f}" if latencies else "",
        "avg_answer_chars": f"{sum(lengths) / len(lengths):.1f}" if lengths else "",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_successful_checkpoint(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    cached: dict[tuple[str, str], dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("error"):
                continue
            cached[(row["mode"], row["id"])] = row
    return cached


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评测项目一 RAG 的生成回答质量")
    parser.add_argument("--questions", type=Path, default=EVAL_DIR / "qa_questions.jsonl")
    parser.add_argument(
        "--modes",
        default="pure_llm,tfidf_rag,embedding_rag,kg_hybrid_rag",
        help="英文逗号分隔的模式名",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--limit", type=int, default=0, help="仅评测前 N 题，0 表示全部")
    parser.add_argument("--sleep", type=float, default=0.2, help="每次 API 调用后的等待秒数")
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", action="store_true", help="从 checkpoint 跳过已完成条目")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not os.getenv("ZHIPUAI_API_KEY"):
        raise SystemExit("请先设置环境变量 ZHIPUAI_API_KEY；当前进程未读取到该变量")
    selected_modes = [method.strip() for method in args.modes.split(",") if method.strip()]
    unknown_modes = [mode for mode in selected_modes if mode not in MODES]
    if unknown_modes:
        raise SystemExit(f"未知模式: {unknown_modes}，可选: {list(MODES)}")

    questions = load_questions(args.questions)
    if args.limit > 0:
        questions = questions[: args.limit]

    need_embedding = any(MODES[mode]["method"] in {"embedding", "hybrid"} for mode in selected_modes)
    app = RAGApp(use_embedding=need_embedding)
    active_modes = []
    for mode in selected_modes:
        method = MODES[mode]["method"]
        if method and method not in app.available_methods:
            print(f"跳过不可用模式 {mode}: {app.embedding_error or '检索器不可用'}")
            continue
        active_modes.append(mode)
    if not active_modes:
        raise SystemExit("没有可执行的评测模式")

    checkpoint_path = args.checkpoint or (args.out_dir / "answer_checkpoint.jsonl")
    cached = load_successful_checkpoint(checkpoint_path) if args.resume else {}
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.resume and checkpoint_path.exists():
        checkpoint_path.unlink()

    print(
        f"题目: {len(questions)} | 模式: {active_modes} | top_k={args.top_k} | "
        f"temperature=0.0 | 目标模型: {os.getenv('ZHIPU_CHAT_MODEL', 'glm-4-flash')}"
    )
    start_all = time.perf_counter()
    rows: list[dict] = []
    for mode in active_modes:
        print(f"\n=== {mode} ({MODES[mode]['label']}) ===")
        for item in questions:
            key = (mode, item["id"])
            if key in cached:
                rows.append(cached[key])
                print(f"[cache] {item['id']} {item['question']}")
                continue
            started = time.perf_counter()
            try:
                row = evaluate_one(
                    app,
                    mode,
                    item,
                    top_k=args.top_k,
                    max_tokens=args.max_tokens,
                )
            except Exception as exc:
                row = make_error_row(mode, item, sanitize_error(exc), time.perf_counter() - started)
            rows.append(row)
            with checkpoint_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            status = "OK" if row["correct"] else "MISS"
            if row["error"]:
                status = "ERROR"
            print(f"[{status}] {row['id']} {row['question']} ({row['latency_s']}s)")
            if args.sleep > 0:
                time.sleep(args.sleep)

    summaries = [summarize(rows, mode) for mode in active_modes]
    summary_path = args.out_dir / "answer_results.csv"
    details_path = args.out_dir / "answer_details.csv"
    write_csv(summary_path, summaries)
    write_csv(details_path, rows)
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    print("\n=== 汇总 ===")
    for summary in summaries:
        print(
            f"{summary['mode_label']}: 可回答准确率={summary['answerable_accuracy']} "
            f"不可回答拒答率={summary['unanswerable_refusal_rate']} "
            f"错误={summary['error_count']} 平均耗时={summary['avg_latency_s']}s"
        )
    print(f"总耗时: {time.perf_counter() - start_all:.1f}s")
    print(f"汇总结果: {summary_path}")
    print(f"逐题明细: {details_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
