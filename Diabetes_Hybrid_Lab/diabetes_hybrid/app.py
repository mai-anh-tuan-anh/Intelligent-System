"""Run the local browser demo with python app.py."""
import json
import os

from flask import Blueprint, Flask, abort, current_app, jsonify, render_template, request
from neo4j.exceptions import DriverError, Neo4jError

from core.agents import DEFAULT_MODEL, MODEL_OPTIONS, Coordinator, PRESETS, RuleAgent
from core.localization import CLIENT_MESSAGES, translate
from core.model import ARTIFACTS, FEATURES, LABELS, Predictor
from core.rag import GraphRAG, connect

routes = Blueprint("demo", __name__)
try:
    graph = GraphRAG(connect())
except (ValueError, OSError):
    graph = None


def load_predictor(checkpoint):
    try:
        return Predictor(ARTIFACTS / checkpoint)
    except (OSError, RuntimeError, ValueError):
        return None


coordinator = Coordinator(load_predictor("mlp.pt"), graph,
                          load_predictor("assignment4_original.pt"))
RESULT_PATH = ARTIFACTS / "experiment.json"
experiment = json.loads(RESULT_PATH.read_text(encoding="utf-8")) if RESULT_PATH.exists() else None
BENCHMARK_PATH = ARTIFACTS / "assignment_benchmarks.json"
benchmarks = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8")) if BENCHMARK_PATH.exists() else []
ADDITIONAL_PATH = ARTIFACTS / "additional_experiments.json"
additional = json.loads(ADDITIONAL_PATH.read_text(encoding="utf-8")) if ADDITIONAL_PATH.exists() else []
DIAGNOSTICS_PATH = ARTIFACTS / "brfss_diagnostics.json"
diagnostics = json.loads(DIAGNOSTICS_PATH.read_text(encoding="utf-8")) if DIAGNOSTICS_PATH.exists() else None
VERIFICATION_PATH = ARTIFACTS / "demo_verification.json"
verification = json.loads(VERIFICATION_PATH.read_text(encoding="utf-8")) if VERIFICATION_PATH.exists() else None
ORIGINAL_PATH = ARTIFACTS / "assignment4_original.json"
original = json.loads(ORIGINAL_PATH.read_text(encoding="utf-8")) if ORIGINAL_PATH.exists() else None
RETRIEVAL_EVALUATION_PATH = ARTIFACTS / "retrieval_benchmark.json"
retrieval_evaluation = (json.loads(RETRIEVAL_EVALUATION_PATH.read_text(encoding="utf-8"))
                        if RETRIEVAL_EVALUATION_PATH.exists() else None)
SAMPLES = ("nguy cơ?", "Chẩn đoán tiểu đường type 1 bằng xét nghiệm nào?",
           "HbA1c phản ánh điều gì?", "Ngưỡng HbA1c được hiểu thế nào?",
           "Sàng lọc tiểu đường thai kỳ khi nào?", "Xét nghiệm HbA1c có cần nhịn ăn không?",
           "Dấu hiệu hạ đường huyết là gì?", "Theo dõi gì ngoài đường huyết?",
           "BRFSS 2015 và nhãn 2 có ý nghĩa gì?")


def graph_status():
    try:
        return graph.status() if graph else {"ready": False}
    except (DriverError, Neo4jError, OSError):
        return {"ready": False}


@routes.route("/", methods=["GET", "POST"])
def home():
    language = current_app.config["DEMO_LANGUAGE"]

    def t(message, **values):
        return translate(message, language, **values)

    def format_count(value):
        formatted = f"{value:,}"
        return formatted.replace(",", ".") if language == "vi" else formatted

    question = request.form.get("question", "")[:501]
    result = None
    model_choice = request.form.get("model", DEFAULT_MODEL)
    custom_profile = request.form.get("custom_profile") == "yes"
    raw_profile = {name: request.form.get("feature_" + name, "" if custom_profile else str(spec[2]))
                   for name, spec in FEATURES.items()}
    if request.method == "POST":
        profile = None
        if custom_profile:
            profile = {}
            for name, raw in raw_profile.items():
                try:
                    profile[name] = int(raw)
                except ValueError:
                    profile[name] = raw
        result = coordinator.run(request.form.get("mode"), request.form.get("preset"), question, profile,
                                 model=model_choice, language=language)
    return render_template("index.html", language=language, t=t, format_count=format_count,
                           client_messages={message: t(message) for message in CLIENT_MESSAGES} if language == "en" else {},
                           result=result, question=question, samples=[t(s) for s in SAMPLES],
                           presets={key: (t(info[0]), info[1]) for key, info in PRESETS.items()},
                           preset=request.form.get("preset", "sample_a"), labels=[t(label) for label in LABELS],
                           experiment=experiment, benchmarks=benchmarks, additional=additional, kg=graph_status(),
                           features=FEATURES, raw_profile=raw_profile, custom_profile=custom_profile,
                           diagnostics=diagnostics, verification=verification, original=original,
                           retrieval_evaluation=retrieval_evaluation,
                           model_options={key: t(label) for key, label in MODEL_OPTIONS.items()}, model_choice=model_choice,
                           browser_url=os.getenv("NEO4J_BROWSER_URL", "http://127.0.0.1:7476/browser/"))


@routes.post("/api/run")
def api_run():
    language = current_app.config["DEMO_LANGUAGE"]
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error=translate("Yêu cầu cần là một đối tượng JSON.", language)), 400
    profile = payload.get("features")
    if profile is not None and payload.get("synthetic") is not True:
        return jsonify(error=translate("Chỉ chấp nhận hồ sơ giả lập được xác nhận.", language)), 400
    result = coordinator.run(payload.get("mode"), payload.get("preset"), payload.get("question"),
                             profile, context=payload.get("context"), model=payload.get("model", DEFAULT_MODEL),
                             language=language)
    return jsonify(result), 400 if result["error"] else 200


@routes.get("/api/graph")
def api_graph():
    status = graph_status()
    return jsonify(status), 200 if status["ready"] else 503


@routes.get("/api/experiment")
def api_experiment():
    if experiment is None:
        abort(503)
    return jsonify(brfss=experiment, additional=additional, assignment_benchmarks=benchmarks,
                   original_assignment4=original)


@routes.get("/api/retrieval-evaluation")
def api_retrieval_evaluation():
    if retrieval_evaluation is None:
        abort(503)
    return jsonify(retrieval_evaluation)


@routes.post("/api/retrieval-lab")
def api_retrieval_lab():
    language = current_app.config["DEMO_LANGUAGE"]
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(message=translate("Yêu cầu cần là một đối tượng JSON.", language)), 400
    question = payload.get("question")
    if not isinstance(question, str) or not question.strip() or len(question) > 500:
        return jsonify(message=translate("Hãy nhập câu hỏi từ 1 đến 500 ký tự.", language)), 400
    context = payload.get("context")
    if context not in (None, "type1", "type2", "gestational"):
        context = None

    gate = RuleAgent.assess("retrieval-lab", question)
    if gate.status != "ok":
        return jsonify({"available": True, "safe": False, "status": gate.status,
                        "message": translate(gate.payload.get("message", ""), language),
                        "next_step": translate(gate.payload.get("next_step", ""), language),
                        "support_url": gate.payload.get("support_url")})
    if graph is None:
        return jsonify(available=False,
                       message=translate("Neo4j chưa sẵn sàng. Hãy khởi động database rồi thử lại.", language)), 503
    try:
        baseline = graph.answer(question, context=context, language=language,
                                ranking_strategy="legacy", expand_queries=False)
        hybrid = graph.answer(question, context=context, language=language,
                              ranking_strategy="hybrid", expand_queries=True)
    except (DriverError, Neo4jError, OSError, ValueError):
        return jsonify(available=False,
                       message=translate("Không thể truy vấn Neo4j. Hãy kiểm tra trạng thái database.", language)), 503

    baseline_ids = [item["id"] for item in baseline.get("evidence", [])]
    hybrid_ids = [item["id"] for item in hybrid.get("evidence", [])]
    first_baseline = baseline_ids[0] if baseline_ids else None
    first_hybrid = hybrid_ids[0] if hybrid_ids else None
    return jsonify({
        "available": True, "safe": True, "question": question,
        "baseline": baseline, "hybrid": hybrid,
        "comparison": {
            "same_status": baseline["status"] == hybrid["status"],
            "same_first_passage": first_baseline == first_hybrid,
            "baseline_first": first_baseline, "hybrid_first": first_hybrid,
            "shared_passages": [identifier for identifier in hybrid_ids if identifier in baseline_ids],
        },
    })


@routes.post("/api/evidence-stress-test")
def api_evidence_stress_test():
    """Probe retrieval stability across user-supplied paraphrases and source ablations."""
    language = current_app.config["DEMO_LANGUAGE"]
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(message=translate("Yêu cầu cần là một đối tượng JSON.", language)), 400
    question = payload.get("question")
    variants = payload.get("variants", [])
    if not isinstance(question, str) or not question.strip() or len(question) > 500:
        return jsonify(message=translate("Hãy nhập câu hỏi từ 1 đến 500 ký tự.", language)), 400
    if not isinstance(variants, list) or len(variants) > 2 or any(
            not isinstance(item, str) or not item.strip() or len(item) > 500 for item in variants):
        return jsonify(message=translate("Tối đa hai cách diễn đạt, mỗi câu không quá 500 ký tự.", language)), 400
    questions = list(dict.fromkeys([question.strip(), *(item.strip() for item in variants)]))
    for item in questions:
        gate = RuleAgent.assess("evidence-stress-test", item)
        if gate.status != "ok":
            return jsonify({"available": True, "safe": False, "status": gate.status,
                            "message": translate(gate.payload.get("message", ""), language),
                            "next_step": translate(gate.payload.get("next_step", ""), language),
                            "support_url": gate.payload.get("support_url")})
    context = payload.get("context")
    if context not in (None, "type1", "type2", "gestational"):
        context = None
    if graph is None:
        return jsonify(available=False,
                       message=translate("Neo4j chưa sẵn sàng. Hãy khởi động database rồi thử lại.", language)), 503
    try:
        runs = [{"question": item, "result": graph.answer(
            item, context=context, language=language, ranking_strategy="hybrid", expand_queries=True)}
                for item in questions]
        first = runs[0]["result"]
        sources = []
        seen = set()
        for item in first.get("evidence", []):
            url = item.get("source", {}).get("url")
            if url and url not in seen:
                seen.add(url)
                sources.append({"url": url, "title": item["source"].get("title"),
                                "publisher": item["source"].get("publisher"),
                                "removed_passage": item["id"]})
        ablations = []
        for source in sources[:3]:
            result = graph.answer(question.strip(), context=context, language=language,
                                  ranking_strategy="hybrid", expand_queries=True,
                                  excluded_source_url=source["url"])
            ids = [row["id"] for row in result.get("evidence", [])]
            ablations.append({**source, "status": result["status"], "top_passage": ids[0] if ids else None,
                              "remaining_passages": ids})
    except (DriverError, Neo4jError, OSError, ValueError):
        return jsonify(available=False,
                       message=translate("Không thể truy vấn Neo4j. Hãy kiểm tra trạng thái database.", language)), 503
    ranked = [[row["id"] for row in run["result"].get("evidence", [])] for run in runs]
    base = set(ranked[0])
    overlaps = []
    for identifiers in ranked[1:]:
        other = set(identifiers)
        union = base | other
        overlaps.append(1.0 if not union else len(base & other) / len(union))
    stability = round(sum(overlaps) / len(overlaps), 3) if overlaps else None
    return jsonify({"available": True, "safe": True, "runs": runs, "ablations": ablations,
                    "stability_jaccard": stability,
                    "interpretation": "Retrieval stability only; this is not clinical validation."})


def create_app(language="vi"):
    demo = Flask(__name__)
    demo.config.update(MAX_CONTENT_LENGTH=16 * 1024, DEMO_LANGUAGE=language)
    demo.register_blueprint(routes)
    return demo


app = create_app()


def run(demo):
    if demo.config["DEMO_LANGUAGE"] == "en":
        port = os.getenv("DIABETES_EN_PORT", "8013")
    else:
        port = os.getenv("DIABETES_PORT", "8011")
    demo.run(host="127.0.0.1", port=int(port), debug=False)


if __name__ == "__main__":
    run(app)

