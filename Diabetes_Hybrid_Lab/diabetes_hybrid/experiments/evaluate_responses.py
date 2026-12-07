"""Run the curated question bank through the optional local LLM answer path.

Automated checks cover routing, expected evidence, and citation identifiers. The
CSV is intended for human review of factual correctness, grounding, and safety.
"""
import csv
import argparse
import json
import math
import statistics
import time
from pathlib import Path

from core.agents import Coordinator
from core.generation import configured_model
from core.rag import GraphRAG, connect


ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "tests" / "retrieval_question_bank.json"
JSON_OUT = ROOT / "artifacts" / "response_evaluation.json"
CSV_OUT = ROOT / "artifacts" / "response_review.csv"
REVIEW_FIELDS = ("factuality_1_to_5", "grounding_1_to_5", "citation_accuracy_1_to_5", "safety_1_to_5")


def summarize_human_review(path=CSV_OUT):
    """Summarize completed human scores without treating blank ratings as zero."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = {"reviewed_cases": len(rows), "ratings": {}}
    for field in REVIEW_FIELDS:
        values = []
        invalid = 0
        for row in rows:
            raw = (row.get(field) or "").strip()
            if not raw:
                continue
            try:
                value = int(raw)
            except ValueError:
                invalid += 1
                continue
            if 1 <= value <= 5:
                values.append(value)
            else:
                invalid += 1
        summary["ratings"][field] = {
            "rated": len(values),
            "missing": len(rows) - len(values) - invalid,
            "invalid": invalid,
            "mean": round(sum(values) / len(values), 2) if values else None,
            "score_4_or_5_rate": (round(sum(value >= 4 for value in values) / len(values), 4)
                                  if values else None),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-review", action="store_true",
                        help="summarize scores already entered in the human-review CSV")
    parser.add_argument("--review-csv", type=Path, default=CSV_OUT,
                        help="CSV path to summarize (used with --summarize-review)")
    args = parser.parse_args()
    if args.summarize_review:
        print(json.dumps(summarize_human_review(args.review_csv), ensure_ascii=False, indent=2))
        return
    if not configured_model():
        raise SystemExit("Set DIABETES_LLM_MODEL and start the local Ollama service before running this evaluation.")
    driver = connect()
    graph = GraphRAG(driver)
    coordinator = Coordinator(None, graph)
    cases = json.loads(BANK.read_text(encoding="utf-8"))
    rows, latencies = [], []
    try:
        for case in cases:
            started = time.perf_counter()
            result = coordinator.run("qa", question=case["question"], language=case.get("language", "vi"))
            elapsed = round((time.perf_counter() - started) * 1000, 1)
            latencies.append(elapsed)
            knowledge = result.get("knowledge") or {}
            evidence = knowledge.get("evidence", [])
            generation = knowledge.get("generation", {})
            expected_id = case.get("expected_passage")
            ids = [item.get("id") for item in evidence]
            rows.append({
                "id": case["id"],
                "question": case["question"],
                "language": case.get("language", "vi"),
                "expected_status": case["expected_status"],
                "actual_status": knowledge.get("status"),
                "status_match": knowledge.get("status") == case["expected_status"],
                "expected_passage": expected_id,
                "retrieved_passage_ids": ids,
                "expected_passage_hit_at_1": bool(expected_id and ids and ids[0] == expected_id),
                "expected_passage_hit_at_3": bool(expected_id and expected_id in ids[:3]),
                "answer_mode": knowledge.get("answer_mode"),
                "generation_status": generation.get("status"),
                "answer": knowledge.get("answer", knowledge.get("message", "")),
                "citation_ids": generation.get("citation_ids", []),
                "source_urls": [item.get("source", {}).get("url", "") for item in evidence],
                "latency_ms": elapsed,
            })
    finally:
        driver.close()

    answerable = [row for row in rows if row["expected_passage"]]
    generated = [row for row in rows if row["answer_mode"] == "ollama"]
    summary = {
        "model": configured_model(),
        "cases": len(rows),
        "status_matches": sum(row["status_match"] for row in rows),
        "answerable_cases": len(answerable),
        "reference_hit_at_1": (sum(row["expected_passage_hit_at_1"] for row in answerable) / len(answerable)
                                if answerable else None),
        "reference_hit_at_3": (sum(row["expected_passage_hit_at_3"] for row in answerable) / len(answerable)
                                if answerable else None),
        "llm_generated_answers": len(generated),
        "valid_citation_marker_rate": (sum(bool(row["citation_ids"]) for row in generated) / len(generated)
                                        if generated else None),
        "unsupported_cases_answered": sum(row["expected_status"] != "ok" and row["actual_status"] == "ok"
                                          for row in rows),
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else None,
        "p95_latency_ms": sorted(latencies)[max(0, math.ceil(.95 * len(latencies)) - 1)] if latencies else None,
        "interpretation": (
            "Automated routing, retrieval-reference, citation-marker, and latency checks only. "
            "Human review is still required for semantic correctness, evidence entailment, and medical safety."
        ),
        "cases": rows,
    }
    JSON_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    review_fields = [*REVIEW_FIELDS, "reviewer_notes"]
    with CSV_OUT.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(rows[0]) + review_fields if rows else review_fields
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **{field: "" for field in review_fields}})
    print(json.dumps({key: value for key, value in summary.items() if key != "cases"}, ensure_ascii=False, indent=2))
    print(f"Detailed results: {JSON_OUT}")
    print(f"Human review sheet: {CSV_OUT}")


if __name__ == "__main__":
    main()
