"""Golden set v2 validation tests (no DB, no LLM)."""

from __future__ import annotations

from app.eval.golden import (
    ALLOWED_CATEGORIES,
    load_corpus_texts,
    load_golden,
    stratified_sample,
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


def test_stratified_sample_includes_both_strata_and_is_deterministic():
    v2 = load_golden("evals/golden/queries_v2.jsonl")
    s1 = stratified_sample(v2, 12, seed=0)
    s2 = stratified_sample(v2, 12, seed=0)
    assert s1 == s2
    assert len(s1) == 12
    assert any(not x["unanswerable"] for x in s1)
    assert any(x["unanswerable"] for x in s1)
    s_two = stratified_sample(v2, 2, seed=3)
    assert sum(1 for x in s_two if not x["unanswerable"]) == 1
    assert sum(1 for x in s_two if x["unanswerable"]) == 1
