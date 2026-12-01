"""Golden set v2 validation tests (no DB, no LLM)."""

from __future__ import annotations

from app.eval.golden import (
    ALLOWED_CATEGORIES,
    load_corpus_texts,
    load_golden,
    validate_golden_v2,
)


def test_golden_v2_valid():
    items = load_golden("evals/golden/queries_v2.jsonl")
    errors = validate_golden_v2(items)
    assert errors == [], f"Golden v2 validation failed: {errors}"


def test_golden_v2_thresholds_and_v1_included():
    v1 = load_golden("evals/golden/queries.jsonl")
    v2 = load_golden("evals/golden/queries_v2.jsonl")
    docs = load_corpus_texts()

    assert len(docs) == 48
    v1_queries = {x["query"] for x in v1}
    v2_v1_queries = {x["query"] for x in v2 if x["source"] == "v1"}
    assert v1_queries == v2_v1_queries

    answerables = [x for x in v2 if not x["unanswerable"]]
    unanswerables = [x for x in v2 if x["unanswerable"]]
    assert len(answerables) >= 200
    assert len(unanswerables) >= 50
    assert sum(1 for x in answerables if x["category"] == "identifier") >= 30
    assert sum(1 for x in answerables if x["category"] == "multi_doc") >= 20
    assert sum(1 for x in unanswerables if x["category"] == "near_miss_unanswerable") >= 25
    assert all(x["category"] in ALLOWED_CATEGORIES for x in v2)
