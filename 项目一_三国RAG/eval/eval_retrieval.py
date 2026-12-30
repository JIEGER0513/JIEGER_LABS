"""检索评测：比较 TF-IDF、BGE Embedding 和 RRF 混合检索的 Hit@1 / Hit@3 / MRR。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_app import RAGApp  # noqa: E402


def load_questions(path: Path) -> list[dict]:
    questions: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            question = item.get("question")
            evidence = item.get("evidence")
            if not question or not evidence:
                raise ValueError(f"{path}:{line_number} 缺少 question 或 evidence")
            if isinstance(evidence, str):
                evidence = [evidence]
            item["evidence"] = [str(keyword) for keyword in evidence if str(keyword)]
            questions.append(item)
    if not questions:
        raise ValueError(f"评测集为空: {path}")
    return questions


def first_hit_rank(hits: list, evidence: list[str]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if any(keyword in hit.text for keyword in evidence):
            return rank
    return None


def evaluate_method(app: RAGApp, questions: list[dict], method: str, top_k: int) -> tuple[dict, list[dict]]:
    details: list[dict] = []
    hit_at_1 = 0
    hit_at_3 = 0
    reciprocal_rank_sum = 0.0
    started = time.perf_counter()
    for item in questions:
        hits = app.retrieve(item["question"], method=method, top_k=top_k)
        rank = first_hit_rank(hits, item["evidence"])
        in_top_1 = rank == 1
        in_top_3 = rank is not None and rank <= 3
        hit_at_1 += int(in_top_1)
        hit_at_3 += int(in_top_3)
        reciprocal_rank_sum += (1.0 / rank) if rank else 0.0
        details.append(
            {
                "method": method,
                "question": item["question"],
                "first_hit_rank": rank if rank is not None else "",
                "hit_at_1": int(in_top_1),
                "hit_at_3": int(in_top_3),
                "top_k_ids": " ".join(str(hit.chunk_id) for hit in hits),
                "top_k_scores": " ".join(f"{hit.score:.6f}" for hit in hits),
                "evidence": " / ".join(item["evidence"]),
            }
        )
    elapsed = time.perf_counter() - started
    count = len(questions)
    summary = {
        "method": method,
        "questions": count,
        "hit_at_1": f"{hit_at_1 / count:.4f}",
        "hit_at_3": f"{hit_at_3 / count:.4f}",
        "mrr": f"{reciprocal_rank_sum / count:.4f}",
        "elapsed_s": f"{elapsed:.2f}",
    }
    return summary, details


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评测三国 RAG 的检索效果")
    parser.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.jsonl")
    parser.add_argument("--top-k", type=int, default=3, choices=range(3, 11), metavar="K")
    parser.add_argument("--methods", default="tfidf,embedding,hybrid")
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    questions = load_questions(args.questions)
    app = RAGApp(use_embedding=True)
    requested_methods = [method.strip() for method in args.methods.split(",") if method.strip()]
    methods = [method for method in requested_methods if method in app.available_methods]
    skipped = [method for method in requested_methods if method not in app.available_methods]

    print(f"评测问题: {len(questions)} | 文档块: {len(app.chunks)} | 可用方法: {app.available_methods}")
    if app.embedding_error:
        print(f"跳过 Embedding 原因: {app.embedding_error}")
    if skipped:
        print(f"已跳过不可用方法: {skipped}")
    if not methods:
        raise SystemExit("没有可评测的检索方法")

    summaries: list[dict] = []
    all_details: list[dict] = []
    for method in methods:
        summary, details = evaluate_method(app, questions, method, top_k=args.top_k)
        summaries.append(summary)
        all_details.extend(details)
        print(
            f"{method:10s} Hit@1={summary['hit_at_1']} Hit@3={summary['hit_at_3']} "
            f"MRR={summary['mrr']} elapsed={summary['elapsed_s']}s"
        )

    summary_path = args.out_dir / "eval_results.csv"
    details_path = args.out_dir / "eval_details.csv"
    write_csv(summary_path, summaries)
    write_csv(details_path, all_details)
    print(f"汇总结果: {summary_path}")
    print(f"逐题明细: {details_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
