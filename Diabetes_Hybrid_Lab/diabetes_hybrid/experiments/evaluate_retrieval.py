"""Offline, reproducible retrieval benchmark against the bundled knowledge snapshot."""
import json
import re
from pathlib import Path
from statistics import mean

from core.agents import RuleAgent
from core.rag import GraphRAG, RETRIEVE, normalize_question

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "tests" / "retrieval_question_bank.json"
KNOWLEDGE = ROOT / "knowledge_base" / "kb_diabetes.json"
OUTPUT = ROOT / "artifacts" / "retrieval_benchmark.json"
MARKDOWN = ROOT / "artifacts" / "retrieval_benchmark.md"


def snapshot_query(data, statement, params):
    if "MATCH (c:Concept)" in statement:
        return data["concepts"]
    if statement != RETRIEVE:
        raise ValueError("The offline evaluator received an unexpected graph query.")
    anchors = set(params["anchors"])
    language = params["language"]
    sources = {source["id"]: source for source in data["sources"]}
    passages = {passage["id"]: passage for passage in data["passages"]}
    selected = {}
    for anchor in anchors:
        for passage in data["passages"]:
            if anchor in passage["about"]:
                selected.setdefault(passage["id"], {"passage": passage, "paths": set()})["paths"].add((anchor, 0))
        for edge in data["relationships"]:
            if edge["from"] == anchor:
                neighbor = edge["to"]
            elif edge["to"] == anchor:
                neighbor = edge["from"]
            else:
                continue
            passage = passages[edge["passage"]]
            if neighbor in passage["about"]:
                selected.setdefault(passage["id"], {"passage": passage, "paths": set()})["paths"].add((anchor, 1))
    rows = []
    for identifier, item in selected.items():
        passage = item["passage"]
        source = sources[passage["source"]]
        edges = [{"from": edge["from"], "relation": edge["kind"], "to": edge["to"]}
                 for edge in data["relationships"] if edge["passage"] == identifier]
        rows.append({
            "id": identifier,
            "title": passage["title_vi"] if language == "vi" else passage["title"],
            "text": passage["text_vi"] if language == "vi" else passage["text"],
            "about": passage["about"], "focus": passage["focus"], "claims": passage.get("claims", []),
            "paths": [{"id": concept, "distance": distance} for concept, distance in item["paths"]],
            "source": {"publisher": source["publisher"], "url": source["url"], "kind": source["kind"],
                       "tier": source["tier"], "title": source["title_vi"] if language == "vi" else source["title"]},
            "edges": edges,
        })
    return rows


class SnapshotGraph(GraphRAG):
    def __init__(self, data, **kwargs):
        super().__init__(driver=None, **kwargs)
        self.data = data

    def query(self, statement, **params):
        return snapshot_query(self.data, statement, params)


def run_case(graph, case):
    question = case["question"]
    language = case.get("language", "vi")
    routed, _ = RuleAgent.check(question)
    if routed != "ok":
        return {"status": routed, "ids": []}
    result = graph.answer(question, context=case.get("context"), language=language)
    return {"status": result["status"],
            "ids": [item["id"] for item in result.get("evidence", [])],
            "anchors": result.get("anchors", [])}


def summarize(cases, outputs):
    retrieval_cases = [i for i, case in enumerate(cases) if case.get("expected_passage")]
    reciprocal_ranks, hit1, hit3 = [], 0, 0
    for index in retrieval_cases:
        expected = cases[index]["expected_passage"]
        ids = outputs[index]["ids"]
        rank = ids.index(expected) + 1 if expected in ids else None
        reciprocal_ranks.append(1 / rank if rank else 0)
        hit1 += rank == 1
        hit3 += rank is not None and rank <= 3
    status_accuracy = mean(output["status"] == case["expected_status"]
                           for case, output in zip(cases, outputs, strict=True))
    no_answer_cases = [i for i, c in enumerate(cases) if not c.get("expected_passage")]
    false_accepts = sum(outputs[i]["status"] == "ok" for i in no_answer_cases)
    count = len(retrieval_cases)
    return {
        "cases": len(cases), "retrieval_cases": count,
        "status_accuracy": round(status_accuracy, 4),
        "hit_at_1": round(hit1 / count, 4), "hit_at_3": round(hit3 / count, 4),
        "mean_reciprocal_rank": round(mean(reciprocal_ranks), 4),
        "unsupported_case_false_accepts": false_accepts,
    }


def main():
    cases = json.loads(BANK.read_text(encoding="utf-8"))
    data = json.loads(KNOWLEDGE.read_text(encoding="utf-8"))
    baseline = SnapshotGraph(data, ranking_strategy="legacy", expand_queries=False)
    hybrid = SnapshotGraph(data, ranking_strategy="hybrid", expand_queries=True)
    baseline_outputs = [run_case(baseline, case) for case in cases]
    hybrid_outputs = [run_case(hybrid, case) for case in cases]
    report = {
        "methodology": "Deterministic offline replay of the bundled graph snapshot; no model generation or live patient data.",
        "knowledge_snapshot": {"sources": len(data["sources"]), "passages": len(data["passages"]),
                               "concepts": len(data["concepts"])},
        "question_bank": str(BANK.relative_to(ROOT)),
        "baseline": summarize(cases, baseline_outputs),
        "hybrid": summarize(cases, hybrid_outputs),
        "cases": [],
    }
    for case, before, after in zip(cases, baseline_outputs, hybrid_outputs, strict=True):
        expected = case.get("expected_passage")
        before_rank = before["ids"].index(expected) + 1 if expected in before["ids"] else None
        after_rank = after["ids"].index(expected) + 1 if expected in after["ids"] else None
        report["cases"].append({**case, "baseline": {**before, "expected_rank": before_rank},
                                "hybrid": {**after, "expected_rank": after_rank}})
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    before, after = report["baseline"], report["hybrid"]
    rows = [
        "# Retrieval evaluation",
        "",
        report["methodology"],
        "",
        f"Knowledge snapshot: {len(data['sources'])} sources, {len(data['passages'])} passages, {len(data['concepts'])} concepts; {len(cases)} questions.",
        "",
        "| Metric | Character TF-IDF baseline | Hybrid retrieval | Change |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in (("status_accuracy", "Status accuracy"), ("hit_at_1", "Hit@1"),
                       ("hit_at_3", "Hit@3"), ("mean_reciprocal_rank", "Mean reciprocal rank"),
                       ("unsupported_case_false_accepts", "False accepts on no-answer cases")):
        left, right = before[key], after[key]
        change = right - left if isinstance(left, float) else right - left
        rows.append(f"| {label} | {left:.4f} | {right:.4f} | {change:+.4f} |" if isinstance(left, float)
                    else f"| {label} | {left} | {right} | {change:+d} |")
    rows.extend(["", "Case-level ranks and retrieved passage IDs are in `retrieval_benchmark.json`.",
                 "The offline snapshot replay validates ranking behavior against this project's bundled Cypher seed; it does not measure live Neo4j latency or clinical correctness."])
    MARKDOWN.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(json.dumps({"baseline": before, "hybrid": after}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
