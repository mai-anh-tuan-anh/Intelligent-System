"""Local graph retrieval and evidence ranking; answer composition is handled by ExplanationAgent."""
import json
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
from neo4j import GraphDatabase, READ_ACCESS, Query
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
RETRIEVE_PATH = ROOT / "knowledge_base/cypher/retrieve.cypher"
if not RETRIEVE_PATH.is_file():
    # Support the current project layout, where the query is stored at the
    # knowledge_base root, while remaining compatible with the documented layout.
    RETRIEVE_PATH = ROOT / "knowledge_base/retrieve.cypher"
RETRIEVE = RETRIEVE_PATH.read_text(encoding="utf-8")
LOCAL_RUNTIME = Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "DiabetesHybridRuntime"
DESKTOP_SETTINGS = LOCAL_RUNTIME / "neo4j-desktop.json"
CONTEXT_TOPICS = {"type1", "type2", "gestational"}
FOLLOW_UP = ("còn", "vậy", "thế", "what about", "and", "how about", "how is it")
SPECIAL_TOPICS = {"fasting", "threshold", "foot", "hypoglycemia", "dka", "followup"}
EXTRA_QUERY_ALIASES = {
    "risk": ("ai co kha nang", "de phat trien", "tang kha nang mac", "who is likely to develop", "higher chance of"),
    "prevention": ("lam cham khoi phat", "giam kha nang mac", "han che nguy co", "delay the onset", "lower the chance of"),
    "symptom": ("bieu hien", "dau hieu ban dau", "nhan biet qua dau hieu", "warning signs", "early signs"),
    "glucose": ("kiem tra duong mau", "phat hien duong huyet cao", "thu duong huyet", "blood sugar test", "check blood glucose"),
    "a1c": ("duong mau trung binh", "chi so duong huyet trung binh", "average glucose over time", "three month blood sugar"),
    "fasting": ("nhin an truoc xet nghiem", "can nhin doi khong", "fast before testing", "fasting requirement"),
    "type1": ("type one", "dai thao duong tu mien", "the autoimmune type", "autoimmune diabetes"),
    "gestational": ("mang bau", "luc mang thai", "during pregnancy", "pregnancy diabetes screening"),
    "hypoglycemia": ("duong mau thap", "ha duong", "low glucose", "low blood sugar signs"),
    "foot": ("vet loet o chan", "cham soc ban chan", "foot wound", "foot ulcer care"),
}
COMMON_QUERY_WORDS = {
    "ai", "co", "cua", "duoc", "gi", "la", "nao", "nhu", "sao", "the", "ve", "va", "den",
    "the", "a", "an", "is", "are", "do", "does", "how", "what", "which", "to", "of", "in",
}
RETRIEVAL_MESSAGES = {
    "vi": ("Neo4j chưa có dữ liệu. Hãy chạy lệnh nạp kho tri thức.",
           "Bạn muốn hỏi về triệu chứng, xét nghiệm, phòng ngừa hay biến chứng?",
           "Kho tri thức chưa có đoạn trực tiếp cho tổ hợp chủ đề và típ này."),
    "en": ("The graph is empty. Run the knowledge seed.",
           "Which topic do you mean: symptoms, testing, prevention, or complications?",
           "The knowledge base has no direct evidence for this topic and diabetes type."),
}
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def normalize(text):
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9_]+", text))


def phrase_in(text, phrase):
    return f" {normalize(phrase)} " in f" {text} "


def normalize_question(text):
    return re.sub(r"\b(tip|type|loai) ([12]) (va|voi|hay) ([12])\b",
                  r"\1 \2 \3 \1 \4", normalize(text))


def resolve_anchors(question, concepts, context=None, *, expand=True):
    """Resolve curated concept aliases, including a small explicit paraphrase map."""
    cleaned = normalize_question(question)
    anchors = [c["id"] for c in concepts if any(phrase_in(cleaned, a) for a in c["aliases"])]
    if expand:
        anchors.extend(concept for concept, phrases in EXTRA_QUERY_ALIASES.items()
                       if any(phrase_in(cleaned, phrase) for phrase in phrases))
    if context in CONTEXT_TOPICS and anchors and not (CONTEXT_TOPICS & set(anchors)):
        if any(cleaned.startswith(normalize(p) + " ") for p in FOLLOW_UP):
            anchors.append(context)
    if "prevention" in anchors and any(phrase_in(cleaned, p) for p in (
            "giảm nguy cơ", "phòng ngừa", "ngăn ngừa", "prevent", "prevention", "lam cham khoi phat",
            "giam kha nang mac", "han che nguy co", "delay the onset", "lower the chance of")):
        anchors = [anchor for anchor in anchors if anchor != "risk"]
    if "diabetes" in anchors and len(anchors) > 1:
        anchors.remove("diabetes")
    return cleaned, list(dict.fromkeys(anchors))


def expanded_scoring_query(cleaned, anchors):
    terms = [cleaned]
    for concept in anchors:
        terms.extend(phrase for phrase in EXTRA_QUERY_ALIASES.get(concept, ())
                     if phrase_in(cleaned, phrase))
    return " ".join(terms)


def bm25_scores(query, documents, k1=1.5, b=0.75):
    """Small-corpus Okapi BM25 scores over normalized word tokens."""
    tokenize = lambda text: [word for word in normalize(text).split() if word not in COMMON_QUERY_WORDS]
    doc_tokens = [tokenize(text) for text in documents]
    query_terms = set(tokenize(query))
    if not doc_tokens or not query_terms:
        return np.zeros(len(documents), dtype=float)
    lengths = np.asarray([len(doc) for doc in doc_tokens], dtype=float)
    average_length = max(float(lengths.mean()), 1.0)
    document_frequency = {term: sum(term in set(doc) for doc in doc_tokens) for term in query_terms}
    scores = []
    count = len(doc_tokens)
    for doc, length in zip(doc_tokens, lengths, strict=True):
        frequencies = {}
        for term in doc:
            if term in query_terms:
                frequencies[term] = frequencies.get(term, 0) + 1
        score = 0.0
        for term, frequency in frequencies.items():
            df = document_frequency[term]
            inverse = np.log(1 + (count - df + 0.5) / (df + 0.5))
            denominator = frequency + k1 * (1 - b + b * length / average_length)
            score += inverse * frequency * (k1 + 1) / denominator
        scores.append(score)
    return np.asarray(scores, dtype=float)


@lru_cache(maxsize=2)
def _sentence_encoder(model_name):
    """Load the optional multilingual encoder once; fail closed to lexical retrieval."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(model_name), None
    except Exception as error:  # Optional dependency/model download may be unavailable.
        return None, f"{type(error).__name__}: {error}"


@lru_cache(maxsize=32)
def _passage_embeddings(model_name, passages):
    model, error = _sentence_encoder(model_name)
    if model is None:
        return None, error
    try:
        vectors = model.encode(list(passages), normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32), None
    except Exception as error:  # Keep the web demo usable if local inference fails.
        return None, f"{type(error).__name__}: {error}"


def semantic_scores(query, rows):
    """Cross-lingual dense similarity for a small set of graph-retrieved passages."""
    model_name = os.getenv("DIABETES_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
    if not model_name or not rows:
        return np.zeros(len(rows), dtype=float), False
    passages = tuple(f"{row['title']}\n{row['text']}" for row in rows)
    document_vectors, error = _passage_embeddings(model_name, passages)
    if document_vectors is None:
        return np.zeros(len(rows), dtype=float), False
    model, error = _sentence_encoder(model_name)
    if model is None:
        return np.zeros(len(rows), dtype=float), False
    try:
        query_vector = model.encode([query], normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)[0]
        # Cosine similarity is in [-1, 1]; map it to [0, 1] for diagnostics and fusion.
        scores = (document_vectors @ np.asarray(query_vector, dtype=np.float32) + 1.0) / 2.0
        return np.clip(scores, 0.0, 1.0), True
    except Exception:
        return np.zeros(len(rows), dtype=float), False


def rank_candidates(rows, cleaned, anchors, *, strategy="hybrid", graph_signals=True,
                    semantic_query=None):
    """Rank graph-constrained passages with lexical and graph evidence."""
    if not rows:
        return []
    corpus = [normalize(f"{row['title']} {row['text']}") for row in rows]
    char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    char_matrix = char_vectorizer.fit_transform(corpus)
    char_scores = (char_matrix @ char_vectorizer.transform([cleaned]).T).toarray().ravel()
    word_scores = np.zeros(len(rows), dtype=float)
    bm25 = np.zeros(len(rows), dtype=float)
    dense_scores = np.zeros(len(rows), dtype=float)
    dense_available = False
    if strategy == "hybrid":
        word_vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                          token_pattern=r"(?u)\b\w+\b")
        word_matrix = word_vectorizer.fit_transform(corpus)
        word_scores = (word_matrix @ word_vectorizer.transform([cleaned]).T).toarray().ravel()
        bm25 = bm25_scores(expanded_scoring_query(cleaned, anchors), corpus)
        if bm25.max() > 0:
            bm25 = bm25 / bm25.max()
        lexical_scores = 0.50 * char_scores + 0.20 * word_scores + 0.30 * bm25
        dense_scores, dense_available = semantic_scores(semantic_query or cleaned, rows)
        if dense_available:
            # Preserve lexical precision while allowing cross-language paraphrase matches.
            lexical_scores = 0.55 * lexical_scores + 0.45 * dense_scores
    else:
        lexical_scores = char_scores

    for index, (row, lexical) in enumerate(zip(rows, lexical_scores, strict=True)):
        direct = {path["id"] for path in row["paths"] if path["distance"] == 0}
        topic_anchors = set(anchors) - CONTEXT_TOPICS - {"diabetes"}
        priority = topic_anchors & SPECIAL_TOPICS
        if priority:
            topic_anchors = priority
        focused = set(row["focus"]) & (topic_anchors or set(anchors))
        graph_bonus = (0.25 * len(direct) + 0.30 * len(focused)) if graph_signals else 0.0
        source_bonus = 0.03 if graph_signals and row["source"]["tier"] == "Public health" else 0.0
        row["score"] = round(float(lexical) + graph_bonus + source_bonus, 4)
        row["retrieval_diagnostics"] = {
            "char_tfidf": round(float(char_scores[index]), 4),
            "word_tfidf": round(float(word_scores[index]), 4),
            "bm25": round(float(bm25[index]), 4),
            "multilingual_semantic": round(float(dense_scores[index]), 4),
            "semantic_available": dense_available,
            "graph_bonus": round(float(graph_bonus), 4),
            "source_bonus": round(float(source_bonus), 4),
        }
        reasons = []
        if graph_signals and direct:
            reasons.append("direct_graph_link")
        if graph_signals and focused:
            reasons.append("focus_match")
        if lexical > 0:
            reasons.append("global_lexical_fallback" if not graph_signals else
                            "hybrid_lexical_match" if strategy == "hybrid" else "character_tfidf_match")
        if dense_available and dense_scores[index] >= 0.55:
            reasons.append("cross_lingual_semantic_match")
        if graph_signals and source_bonus:
            reasons.append("public_health_priority")
        row["retrieval_reasons"] = reasons
    return sorted(rows, key=lambda row: (-row["score"], row["id"]))


def topical_terms(cleaned):
    generic = COMMON_QUERY_WORDS | {
        "diabetes", "diabetic", "diabet", "dai", "thao", "tieu", "duong",
        "benh", "type", "tip", "loai",
    }
    return set(cleaned.split()) - generic


def has_topical_overlap(cleaned, rows):
    """Require at least one non-generic query term to occur in retrieved text."""
    terms = topical_terms(cleaned)
    if not terms:
        return False
    return any(terms & set(normalize(f"{row['title']} {row['text']}").split()) for row in rows)


def connect():
    if DESKTOP_SETTINGS.is_file():
        settings = json.loads(DESKTOP_SETTINGS.read_text(encoding="utf-8-sig"))
        # Keep a manually selected connection independent of the saved Desktop credentials.
        if os.getenv("NEO4J_URI") in (None, settings["NEO4J_URI"]):
            for key in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE",
                        "NEO4J_BROWSER_URL", "DIABETES_PORT"):
                os.environ.setdefault(key, settings[key])
    credential = LOCAL_RUNTIME / "neo4j-password.txt"
    password = os.getenv("NEO4J_PASSWORD")
    uri = os.getenv("NEO4J_URI")
    if password is None and uri is None and credential.is_file():
        password = credential.read_text(encoding="utf-8").strip()
    if not password:
        raise ValueError("Neo4j password is missing")
    return GraphDatabase.driver(uri or "bolt://127.0.0.1:7689",
                                auth=(os.getenv("NEO4J_USER", "neo4j"), password),
                                connection_timeout=3.0, connection_acquisition_timeout=5.0,
                                max_transaction_retry_time=0.0)


class GraphRAG:
    def __init__(self, driver, *, ranking_strategy="hybrid", expand_queries=True):
        self.driver = driver
        self.ranking_strategy = ranking_strategy
        self.expand_queries = expand_queries

    def query(self, statement, **params):
        with self.driver.session(database=os.getenv("NEO4J_DATABASE", "neo4j"),
                                 default_access_mode=READ_ACCESS) as session:
            return session.run(Query(statement, timeout=4.0), **params).data()

    def status(self):
        nodes = self.query("MATCH (n) RETURN labels(n)[0] AS label, count(n) AS total")
        edges = self.query("MATCH ()-[r]->() RETURN type(r) AS relation, count(r) AS total")
        return {"ready": any(row["label"] == "Passage" for row in nodes),
                "nodes": nodes, "edges": edges}

    def answer(self, question, context=None, language="en", *, ranking_strategy=None,
               expand_queries=None, excluded_source_url=""):
        messages = RETRIEVAL_MESSAGES[language]
        concepts = self.query("MATCH (c:Concept) RETURN c.id AS id, c.aliases AS aliases ORDER BY c.id")
        use_expansion = self.expand_queries if expand_queries is None else expand_queries
        strategy = self.ranking_strategy if ranking_strategy is None else ranking_strategy
        cleaned, anchors = resolve_anchors(question, concepts, context, expand=use_expansion)
        if not concepts:
            return {"status": "empty_graph", "message": messages[0]}
        if anchors == ["diabetes"] and any(phrase_in(cleaned, p) for p in ("thế nào", "có sao không", "nguy hiểm không", "is it serious")):
            return {"status": "insufficient", "message": messages[1]}
        # If no curated alias matched, search all graph-linked passages using
        # lexical evidence. This recovers unfamiliar wording without claiming
        # semantic/vector retrieval or returning a passage on graph popularity alone.
        lexical_fallback = not anchors or (anchors == ["diabetes"] and bool(topical_terms(cleaned)))
        query_anchors = [concept["id"] for concept in concepts] if lexical_fallback else anchors
        rows = self.query(RETRIEVE, anchors=query_anchors, language=language,
                          excluded_source_url=excluded_source_url or "")
        if not rows:
            return {"status": "insufficient", "message": messages[2]}
        if lexical_fallback and (context in CONTEXT_TOPICS or not has_topical_overlap(cleaned, rows)):
            return {"status": "insufficient", "message": messages[1]}

        rows = rank_candidates(rows, cleaned, anchors, strategy=strategy,
                               graph_signals=not lexical_fallback, semantic_query=question)
        specific = set(anchors) & CONTEXT_TOPICS
        topic_anchors = set(anchors) - CONTEXT_TOPICS - {"diabetes"}
        priority = topic_anchors & SPECIAL_TOPICS
        if priority:
            topic_anchors = priority
        ordered = rows
        if specific == {"type1", "type2"} and not topic_anchors:
            focused = [row for row in ordered if set(row["focus"]) & specific]
            ordered = focused if focused else ordered
            # Give each subtype representation before filling the last citation.
            per_type = [next((row for row in ordered if row["about"] == [subtype]), None)
                        for subtype in ("type1", "type2")]
            selected = [row for row in per_type if row is not None]
            ordered = selected + [row for row in ordered if row not in selected]
        if len(specific) == 1:
            grounded = [row for row in ordered
                        if any(p["id"] in specific and p["distance"] == 0 for p in row["paths"])]
            if topic_anchors:
                grounded = [row for row in grounded if any(
                    p["id"] in topic_anchors and p["distance"] == 0 for p in row["paths"])]
            if not grounded:
                return {"status": "insufficient", "anchors": anchors,
                        "message": messages[2]}
            ordered = grounded
            if not topic_anchors:
                ordered = sorted(ordered, key=lambda row: not bool(set(row["focus"]) & specific))
        elif topic_anchors:
            focused = [row for row in ordered if set(row["focus"]) & topic_anchors]
            if focused:
                ordered = focused
        distinct = {}
        for row in ordered:
            distinct.setdefault(row["source"]["url"], row)
        evidence = list(distinct.values())[:3]
        if not topic_anchors and len(specific) == 1 and (
                cleaned.startswith("what is ") or phrase_in(cleaned, "là gì")):
            definition = next((row for row in distinct.values() if set(row["about"]) == specific), None)
            if definition:
                evidence = ([definition] + [row for row in evidence if row["id"] != definition["id"]])[:3]
        if "fasting" in priority:
            evidence.sort(key=lambda row: row["source"]["tier"] != "Public health")
        return {"status": "ok", "anchors": anchors, "evidence": evidence,
                "retrieval_method": ("global lexical fallback" if lexical_fallback else
                                     "char TF-IDF + graph evidence" if strategy == "legacy" else
                                     "multilingual embeddings + char/word TF-IDF + BM25 + graph evidence"
                                     if any(item.get("retrieval_diagnostics", {}).get("semantic_available")
                                            for item in evidence) else
                                     "char TF-IDF + word TF-IDF + BM25 + graph evidence (embedding fallback)"),
                "context": next(iter(specific)) if len(specific) == 1 else None}

