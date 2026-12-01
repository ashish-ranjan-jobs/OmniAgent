"""Unit tests for the optional RAGAS adapter (no ragas required in core CI)."""

from __future__ import annotations

import pytest

from app.eval.ragas_adapter import build_samples


def test_build_samples_filters_refused_unanswerable_and_errors():
    rows = [
        {
            "id": "q1",
            "query": "what is rrf?",
            "unanswerable": False,
            "refused": False,
            "error": None,
            "answer": "RRF fuses rankings [1].",
            "evidence": [{"content": "RRF uses 1/(K+rank)."}],
        },
        {
            "id": "q2",
            "query": "refused ans",
            "unanswerable": False,
            "refused": True,
            "error": None,
            "answer": "Refused",
            "evidence": [],
        },
        {
            "id": "q3",
            "query": "unanswerable",
            "unanswerable": True,
            "refused": True,
            "error": None,
            "answer": "Refused",
            "evidence": [],
        },
        {
            "id": "q4",
            "query": "errored",
            "unanswerable": False,
            "refused": False,
            "error": "timeout",
            "answer": "",
            "evidence": [],
        },
    ]
    samples = build_samples(rows)
    assert samples == [
        {
            "id": "q1",
            "user_input": "what is rrf?",
            "retrieved_contexts": ["RRF uses 1/(K+rank)."],
            "response": "RRF fuses rankings [1].",
        }
    ]


def test_ragas_score_importable_when_extra_installed():
    pytest.importorskip("ragas")
    from app.eval.ragas_adapter import score

    assert callable(score)
