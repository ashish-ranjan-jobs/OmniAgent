"""Unit tests for the optional RAGAS adapter (no ragas required in core CI)."""

from __future__ import annotations

import json

import pytest

from app.eval.ragas_adapter import build_samples, run_ragas_mode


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


async def test_run_ragas_mode_records_judge_metadata(tmp_path, monkeypatch):
    run_dir = tmp_path / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "default.jsonl").write_text(
        json.dumps(
            {
                "id": "q1",
                "query": "what is rrf?",
                "unanswerable": False,
                "refused": False,
                "error": None,
                "answer": "RRF [1].",
                "evidence": [{"content": "c"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    from app.eval import ragas_adapter

    monkeypatch.setattr(
        ragas_adapter,
        "score",
        lambda samples, s: [
            {
                "id": samples[0]["id"],
                "user_input": samples[0]["user_input"],
                "faithfulness": 1.0,
                "context_precision": 1.0,
            }
        ],
    )
    payload = await run_ragas_mode("r1", runs_root=str(tmp_path))
    assert "judge" in payload["manifest"]
    assert "same_family_judge" in payload["manifest"]["judge"]


async def test_judge_model_without_base_url_shared_by_main_and_ragas(
    tmp_path, monkeypatch
):
    from app.core.config import get_settings
    from app.llm.client import build_judge_client, resolve_judge_config

    get_settings.cache_clear()
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "llama3.2:3b")
    monkeypatch.setenv("LLM_FAMILY", "llama")
    monkeypatch.setenv("EVAL_JUDGE_BASE_URL", "")
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("EVAL_JUDGE_FAMILY", "qwen")
    get_settings.cache_clear()

    conn, meta = resolve_judge_config()
    assert conn["base_url"] == "http://localhost:11434/v1"
    assert conn["model"] == "qwen2.5:3b"
    assert meta["model"] == "qwen2.5:3b"
    assert meta["same_family_judge"] is False

    client, client_meta = build_judge_client()
    assert client.model_for("strong") == "qwen2.5:3b"
    assert client_meta == meta

    run_dir = tmp_path / "r2"
    run_dir.mkdir(parents=True)
    (run_dir / "default.jsonl").write_text(
        json.dumps(
            {
                "id": "q1",
                "query": "what is rrf?",
                "unanswerable": False,
                "refused": False,
                "error": None,
                "answer": "RRF [1].",
                "evidence": [{"content": "c"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    from app.eval import ragas_adapter

    monkeypatch.setattr(
        ragas_adapter,
        "score",
        lambda samples, s: [
            {
                "id": samples[0]["id"],
                "user_input": samples[0]["user_input"],
                "faithfulness": 1.0,
                "context_precision": 1.0,
            }
        ],
    )
    payload = await run_ragas_mode("r2", runs_root=str(tmp_path))
    assert payload["manifest"]["judge"]["model"] == "qwen2.5:3b"
    assert payload["manifest"]["judge"]["same_family_judge"] is False
    get_settings.cache_clear()


def test_ragas_imports_smoke():
    pytest.importorskip("ragas")
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference

    assert all(
        x is not None
        for x in (
            EvaluationDataset,
            SingleTurnSample,
            evaluate,
            LangchainLLMWrapper,
            Faithfulness,
            LLMContextPrecisionWithoutReference,
        )
    )
