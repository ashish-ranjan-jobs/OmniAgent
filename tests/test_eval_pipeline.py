"""Unit tests for B1/B2/B3/B5-curve/B6 eval pipeline (no DB, no real LLM)."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.agents.graph import build_graph
from app.core.config import get_settings
from app.eval.generate import (
    full_settings_snapshot,
    generate_arm,
    generate_paired_arms,
    read_jsonl,
)
from app.eval.judge import (
    _validate_answer,
    _validate_context,
    _validate_grounded,
    judge_arm,
)
from app.eval.report import aggregate_triad, paired_reflection_summary, write_reports
from app.eval.runner import (
    compute_abstention_curve,
    compute_judge_agreement,
    export_labels_for_run,
    prepare_run_manifest,
)
from app.llm.client import LLMClient, LLMResult, LLMUnavailableError, build_judge_client
from app.retrieval.pipeline import Evidence


def test_build_judge_client_fallback_to_generator_warns(monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("EVAL_JUDGE_BASE_URL", "")
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "")
    monkeypatch.setenv("LLM_FAMILY", "llama")
    get_settings.cache_clear()
    client, meta = build_judge_client()
    assert meta["same_family_judge"] is True
    assert client._temperature == 0.0
    assert client._fallback is None
    get_settings.cache_clear()


def test_build_judge_client_independent_family(monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("EVAL_JUDGE_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("EVAL_JUDGE_FAMILY", "qwen")
    monkeypatch.setenv("LLM_FAMILY", "llama")
    get_settings.cache_clear()
    client, meta = build_judge_client()
    assert meta["same_family_judge"] is False
    assert meta["model"] == "qwen2.5:7b"
    assert client._temperature == 0.0
    assert client._fallback is None
    get_settings.cache_clear()


class _FakeRetriever:
    async def retrieve(self, query, flags=None):
        return [
            Evidence(
                chunk_id=f"c{i}",
                document_id=f"d{i}",
                content=f"fact {i}",
                title=f"doc-{i}",
                scores={"rerank": 0.9 - i * 0.1},
            )
            for i in range(3)
        ], {"fake_ms": 1}


class _FlakyGenLLM:
    def __init__(self, fail_ids: set[str]):
        self.fail_ids = fail_ids
        self.calls: list[str] = []

    async def complete(self, role, system, user, *, json_mode=False, trace=None, node=""):
        self.calls.append(node)
        if any(fid in user for fid in self.fail_ids):
            raise LLMUnavailableError("simulated timeout")
        if trace is not None:
            trace.append(
                {
                    "node": node,
                    "model": "fake",
                    "latency_ms": 1,
                    "input_tokens": 5,
                    "output_tokens": 3,
                }
            )
        if node == "planner":
            return LLMResult(text='{"subqueries": ["q1"]}', model="fake", latency_ms=1)
        if node == "fact_checker":
            return LLMResult(
                text=(
                    '{"verdicts": [{"claim": "c", "supported": true, '
                    '"evidence_ids": [1], "reason": "ok"}]}'
                ),
                model="fake",
                latency_ms=1,
            )
        return LLMResult(text="Answer [1].", model="fake", latency_ms=1)


async def test_generate_arm_streams_jsonl_and_resumes(tmp_path):
    golden = [
        {"id": "q0001", "query": "ok query", "unanswerable": False},
        {"id": "q0002", "query": "flaky query", "unanswerable": False},
    ]
    llm1 = _FlakyGenLLM(fail_ids={"flaky query"})
    g1 = build_graph(llm1, _FakeRetriever(), checkpointer=MemorySaver(), refusal_min_evidence=3)
    rows1 = await generate_arm(
        "reflection_off", golden, graph=g1, run_dir=tmp_path, max_item_retries=1
    )
    by_id1 = {r["id"]: r for r in rows1}
    assert by_id1["q0001"]["error"] is None
    assert by_id1["q0001"]["llm_calls"] == 3
    assert by_id1["q0002"]["error"] == "simulated timeout"

    # Resume with fixed LLM: q0001 skipped, q0002 retried and succeeds
    llm2 = _FlakyGenLLM(fail_ids=set())
    g2 = build_graph(llm2, _FakeRetriever(), checkpointer=MemorySaver(), refusal_min_evidence=3)
    rows2 = await generate_arm("reflection_off", golden, graph=g2, run_dir=tmp_path)
    by_id2 = {r["id"]: r for r in rows2}
    assert by_id2["q0002"]["error"] is None
    assert by_id2["q0002"]["answer"] == "Answer [1]."
    # q0001 was not re-run (only 1 planner call for q0002)
    assert llm2.calls.count("planner") == 1


class _FakeJudgeLLM(LLMClient):
    def __init__(self, unparseable_grounded: bool = False):
        super().__init__(primary=NS(), fallback=None, temperature=0.0)
        self.unparseable_grounded = unparseable_grounded

    async def complete(self, role, system, user, *, json_mode=False, trace=None, node=""):
        if "context" in system.lower() or "passages" in user.lower():
            return LLMResult(text='{"relevance": [1, 0, 1]}', model="qwen", latency_ms=1)
        if "groundedness" in system.lower():
            if self.unparseable_grounded:
                return LLMResult(text="not json at all", model="qwen", latency_ms=1)
            return LLMResult(
                text='{"claims": [{"claim": "Answer", "supported": true}]}',
                model="qwen",
                latency_ms=1,
            )
        return LLMResult(text='{"relevant": true}', model="qwen", latency_ms=1)


async def test_judge_arm_handles_parse_error_and_false_refusal(tmp_path):
    gen_rows = [
        {
            "id": "q1",
            "query": "ans ok",
            "unanswerable": False,
            "arm": "reflection_off",
            "answer": "Answer [1].",
            "refused": False,
            "evidence": [{"n": 1, "title": "d", "content": "fact"}],
            "self_verdicts": [{"claim": "Answer", "supported": True}],
            "error": None,
        },
        {
            "id": "q2",
            "query": "ans refused",
            "unanswerable": False,
            "arm": "reflection_off",
            "answer": "Refused.",
            "refused": True,
            "evidence": [],
            "self_verdicts": [],
            "error": None,
        },
        {
            "id": "q3",
            "query": "unans",
            "unanswerable": True,
            "arm": "reflection_off",
            "answer": "Refused.",
            "refused": True,
            "evidence": [],
            "self_verdicts": [],
            "error": None,
        },
    ]
    (tmp_path / "reflection_off.jsonl").write_text(
        "\n".join(json.dumps(r) for r in gen_rows) + "\n", encoding="utf-8"
    )
    judged = await judge_arm(
        "reflection_off", tmp_path, _FakeJudgeLLM(unparseable_grounded=True)
    )
    by_id = {r["id"]: r for r in judged}
    assert "groundedness_judge" not in by_id["q1"]
    assert by_id["q1"]["judge_errors"]["groundedness_judge"] == "unparseable_judge_output"
    assert by_id["q2"]["false_refusal"] is True
    assert by_id["q3"]["correct_refusal"] is True


def test_paired_report_has_unpaired_heading_and_warning(tmp_path):
    off = [
        {
            "id": "q1",
            "query": "q1",
            "unanswerable": False,
            "groundedness_judge": 0.5,
            "answer_relevance": 1.0,
            "context_relevance": 0.5,
        }
    ]
    on = [
        {
            "id": "q1",
            "query": "q1",
            "unanswerable": False,
            "groundedness_judge": 1.0,
            "answer_relevance": 1.0,
            "context_relevance": 0.5,
        }
    ]
    paired = paired_reflection_summary(off, on)
    payload = {
        "mode": "reflection",
        "manifest": {
            "judge": {"model": "llama3.2:3b", "family": "llama", "same_family_judge": True},
            "generator": {
                "strong_model": "llama3.2:3b",
                "fast_model": "llama3.2:3b",
                "family": "llama",
            },
            "host": {},
            "git": {},
        },
        "max_reflections_off": 0,
        "max_reflections_on": 2,
        "avg_reflections_on": 1.0,
        "paired": paired,
        "aggregate_reflection_off": {"n_scored": 1, "n_unanswerable": 0, "n_errors": 0},
        "aggregate_reflection_on": {"n_scored": 1, "n_unanswerable": 0, "n_errors": 0},
        "delta": {
            "groundedness": {"off": 0.5, "on": 1.0, "delta": 0.5},
            "hallucination_rate": {
                "off": 0.5,
                "on": 0.0,
                "reduction_absolute": 0.5,
                "reduction_percent": 100.0,
            },
            "answer_relevance_delta": 0.0,
            "context_relevance_delta": 0.0,
            "refusal_accuracy_delta": None,
            "n_scored": 1,
            "n_unanswerable": 0,
        },
    }
    _, md_path = write_reports("reflection", payload, out_dir=str(tmp_path))
    md = md_path.read_text(encoding="utf-8")
    assert "same_family_judge: true" in md
    assert "unpaired — not for inference" in md
    assert "95% CI excludes 0" in md


def test_compute_abstention_curve():
    items = [
        {"unanswerable": False, "confidence": 0.9, "signal": "rerank"},
        {"unanswerable": False, "confidence": 0.7, "signal": "rerank"},
        {"unanswerable": True, "confidence": 0.2, "signal": "rerank"},
        {"unanswerable": True, "confidence": 0.1, "signal": "rerank"},
    ]
    res = compute_abstention_curve(items)
    assert res["auroc"] == 1.0
    assert res["recommended_threshold"] == 0.7
    assert res["recommended_answer_rate"] == 1.0


def test_export_labels_and_judge_agreement(tmp_path):
    run_id = "r1"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "default.jsonl").write_text(
        json.dumps(
            {
                "id": "q1",
                "query": "q1",
                "evidence": [{"n": 1, "title": "d1", "content": "c1"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "default.judged.jsonl").write_text(
        json.dumps(
            {
                "id": "q1",
                "query": "q1",
                "judge_claims": [
                    {"claim": "c1", "supported": True},
                    {"claim": "c2", "supported": False},
                    {"claim": "c3", "supported": True},
                    {"claim": "c4", "supported": False},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    to_label, key_path = export_labels_for_run(
        run_id, n=4, seed=0, runs_root=str(tmp_path / "runs"), out_dir=str(tmp_path / "labels")
    )
    rows = [json.loads(line) for line in to_label.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4
    assert all(r["human_supported"] is None for r in rows)
    assert all("judge_supported" not in r for r in rows)

    with pytest.raises(ValueError, match="human_supported is null"):
        compute_judge_agreement(to_label, key_path)

    # Fill in identical labels to key -> kappa = 1.0 -> PASS
    key_map = {
        r["item_id"]: r["judge_supported"]
        for r in (
            json.loads(line) for line in key_path.read_text(encoding="utf-8").splitlines()
        )
    }
    for r in rows:
        r["human_supported"] = key_map[r["item_id"]]
    to_label.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    agr = compute_judge_agreement(to_label, key_path)
    assert agr["kappa"] == 1.0
    assert agr["status"] == "PASS"


def test_judge_validators_string_booleans_and_context_length():
    # M1: string "false" -> False; "maybe" -> None (invalid)
    g_false = _validate_grounded({"claims": [{"claim": "a", "supported": "false"}]})
    assert g_false == [{"claim": "a", "supported": False}]
    assert _validate_grounded({"claims": [{"claim": "a", "supported": "maybe"}]}) is None

    assert _validate_answer({"relevant": "false"}) is False
    assert _validate_answer({"relevant": "maybe"}) is None

    # M2: context relevance length validation
    assert _validate_context({"relevance": [1]}, n_passages=3) is None
    assert _validate_context({"relevance": [1, 0, 1, 1]}, n_passages=3) is None
    assert _validate_context({"relevance": [1, "false", "yes"]}, n_passages=3) == [1, 0, 1]


async def test_resume_recovers_items_that_exhausted_retries(tmp_path):
    golden = [
        {"id": "q1", "query": "first", "unanswerable": False},
        {"id": "q2", "query": "second", "unanswerable": False},
    ]

    class AlwaysFailGraph:
        async def ainvoke(self, *args, **kwargs):
            raise LLMUnavailableError("outage")

    rows1 = await generate_arm(
        "reflection_off", golden, graph=AlwaysFailGraph(), run_dir=tmp_path, max_item_retries=2
    )
    assert all(r["error"] == "outage" for r in rows1)

    class AlwaysSucceedGraph:
        async def ainvoke(self, state, *args, **kwargs):
            return {
                "answer": f"ok:{state['query']}",
                "refused": False,
                "refusal_reason": "",
                "retrieval_confidence": 0.9,
                "evidence": [],
                "verdicts": [],
                "reflection_count": 0,
                "trace": [],
            }

    rows2 = await generate_arm(
        "reflection_off", golden, graph=AlwaysSucceedGraph(), run_dir=tmp_path, max_item_retries=2
    )
    assert all(r["error"] is None for r in rows2)
    raw = read_jsonl(tmp_path / "reflection_off.jsonl")
    for qid in ("q1", "q2"):
        assert sum(1 for r in raw if r["id"] == qid and r["error"] is None) == 1


async def test_generate_arm_catches_unexpected_runtime_error(tmp_path):
    golden = [
        {"id": "q1", "query": "boom", "unanswerable": False},
        {"id": "q2", "query": "ok", "unanswerable": False},
    ]

    class BoomOnceGraph:
        async def ainvoke(self, state, *args, **kwargs):
            if state["query"] == "boom":
                raise RuntimeError("node exploded")
            return {"answer": "good", "trace": []}

    rows = await generate_arm(
        "default", golden, graph=BoomOnceGraph(), run_dir=tmp_path, max_item_retries=1
    )
    by_id = {r["id"]: r for r in rows}
    assert by_id["q1"]["error"] == "node exploded"
    assert by_id["q1"]["error_type"] == "RuntimeError"
    assert by_id["q2"]["error"] is None
    assert by_id["q2"]["answer"] == "good"


async def test_reflection_manifest_snapshot_and_resume_drift(tmp_path):
    golden_file = tmp_path / "golden.jsonl"
    golden_file.write_text('{"id":"q1","query":"q","unanswerable":false}\n', encoding="utf-8")
    s = get_settings()
    arms_snap = {
        "reflection_off": full_settings_snapshot(s, max_reflections=0),
        "reflection_on": full_settings_snapshot(s, max_reflections=s.max_reflections),
    }
    run_dir = tmp_path / "run1"
    m = await prepare_run_manifest(
        run_dir=run_dir,
        golden_path=str(golden_file),
        arms_snap=arms_snap,
        judge_meta={"model": "qwen", "family": "qwen", "same_family_judge": False},
        is_resume=False,
        interleaved=True,
        include_corpus=False,
    )
    for arm_name, expected_r in (("reflection_off", 0), ("reflection_on", s.max_reflections)):
        snap = m["arms"][arm_name]
        for key in (
            "abstain_enabled",
            "abstain_min_rerank_score",
            "rerank_enabled",
            "retrieval_top_k",
        ):
            assert key in snap
        assert snap["max_reflections"] == expected_r
    assert m["interleaved"] is True

    # Mutate golden file -> resume without --force-resume must fail non-zero
    golden_file.write_text('{"id":"q1","query":"changed","unanswerable":false}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="Manifest drift detected"):
        await prepare_run_manifest(
            run_dir=run_dir,
            golden_path=str(golden_file),
            arms_snap=arms_snap,
            judge_meta={"model": "qwen", "family": "qwen", "same_family_judge": False},
            is_resume=True,
            force_resume=False,
            include_corpus=False,
        )

    # With force_resume=True -> records resume_overrides
    resumed = await prepare_run_manifest(
        run_dir=run_dir,
        golden_path=str(golden_file),
        arms_snap=arms_snap,
        judge_meta={"model": "qwen", "family": "qwen", "same_family_judge": False},
        is_resume=True,
        force_resume=True,
        include_corpus=False,
    )
    assert len(resumed["resume_overrides"]) == 1
    assert "golden.sha256" in resumed["resume_overrides"][0]["diff"][0]


async def test_generate_paired_arms_interleaves_per_item(tmp_path):
    order: list[tuple[str, str]] = []

    def make_graph(arm: str):
        class RecGraph:
            async def ainvoke(self, state, *args, **kwargs):
                order.append((arm, state["query"]))
                return {"answer": arm, "trace": []}

        return RecGraph()

    golden = [
        {"id": "q1", "query": "first", "unanswerable": False},
        {"id": "q2", "query": "second", "unanswerable": False},
    ]
    await generate_paired_arms(
        [("reflection_off", make_graph("off")), ("reflection_on", make_graph("on"))],
        golden,
        run_dir=tmp_path,
    )
    assert order == [
        ("off", "first"),
        ("on", "first"),
        ("off", "second"),
        ("on", "second"),
    ]


def test_judge_family_undeclared_and_same_model_override(monkeypatch, tmp_path):
    # Case 1: endpoint configured, EVAL_JUDGE_FAMILY empty -> same_family_judge is None + warning
    get_settings.cache_clear()
    monkeypatch.setenv("EVAL_JUDGE_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("EVAL_JUDGE_FAMILY", "")
    monkeypatch.setenv("LLM_MODEL", "llama3.2:3b")
    monkeypatch.setenv("LLM_FAMILY", "llama")
    get_settings.cache_clear()
    _, meta_undecl = build_judge_client()
    assert meta_undecl["same_family_judge"] is None

    _, md_path = write_reports(
        "triad",
        {
            "mode": "triad",
            "manifest": {"judge": meta_undecl, "generator": {}, "host": {}, "git": {}},
            "aggregate": {"n_scored": 0, "n_unanswerable": 0, "n_errors": 0},
        },
        out_dir=str(tmp_path),
    )
    assert "judge family undeclared" in md_path.read_text(encoding="utf-8").lower()

    # Case 2: judge model equals LLM_FAST_MODEL -> same_family_judge True even if family differs
    get_settings.cache_clear()
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "llama3.2:3b")
    monkeypatch.setenv("EVAL_JUDGE_FAMILY", "qwen")
    monkeypatch.setenv("LLM_FAST_MODEL", "llama3.2:3b")
    get_settings.cache_clear()
    _, meta_same_model = build_judge_client()
    assert meta_same_model["same_family_judge"] is True
    get_settings.cache_clear()


async def test_export_labels_short_stratum_meta_and_judge_terminal_skip(tmp_path):
    run_id = "r2"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "default.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "query": "q1",
                        "unanswerable": False,
                        "refused": False,
                        "answer": "ans",
                        "evidence": [{"n": 1, "title": "d1", "content": "c1"}],
                        "error": None,
                    }
                ),
                json.dumps(
                    {
                        "id": "q2",
                        "query": "q2",
                        "unanswerable": False,
                        "refused": False,
                        "answer": "ans",
                        "evidence": [],
                        "error": None,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "default.judged.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "query": "q1",
                        "judge": {
                            "model": "llama3.2:3b",
                            "family": "unknown",
                            "same_family_judge": None,
                        },
                        "judge_claims": [{"claim": "c1", "supported": True}],
                        "judge_errors": {},
                        "error": None,
                    }
                ),
                json.dumps(
                    {
                        "id": "q2",
                        "query": "q2",
                        "judge": {
                            "model": "llama3.2:3b",
                            "family": "unknown",
                            "same_family_judge": None,
                        },
                        "judge_errors": {"context_relevance": "no_evidence"},
                        "error": None,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # N1: requesting n=10 when only 1 positive and 0 negatives exist -> writes key_r2.meta.json
    _, key_path = export_labels_for_run(
        run_id, n=10, seed=0, runs_root=str(tmp_path / "runs"), out_dir=str(tmp_path / "labels")
    )
    meta_path = key_path.parent / f"key_{run_id}.meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["actual_n"] == 1
    assert meta["positive_count"] == 1
    assert meta["negative_count"] == 0

    # N2: judge_arm skips q2 whose only judge_error is terminal ("no_evidence")
    class CountingJudge(_FakeJudgeLLM):
        def __init__(self):
            super().__init__()
            self.calls = 0

        async def complete(self, role, system, user, *, json_mode=False, trace=None, node=""):
            self.calls += 1
            return await super().complete(
                role, system, user, json_mode=json_mode, trace=trace, node=node
            )

    cj = CountingJudge()
    await judge_arm("default", run_dir, cj)
    assert cj.calls == 0


async def test_rejudge_rescores_with_new_judge_and_updates_manifest_history(tmp_path):
    run_dir = tmp_path / "run_rejudge"
    run_dir.mkdir(parents=True)
    (run_dir / "default.jsonl").write_text(
        json.dumps(
            {
                "id": "q1",
                "query": "what is rrf?",
                "unanswerable": False,
                "arm": "default",
                "answer": "RRF uses ranks [1].",
                "refused": False,
                "evidence": [{"n": 1, "title": "rrf", "content": "RRF uses ranks."}],
                "self_verdicts": [],
                "error": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class NamedJudge(_FakeJudgeLLM):
        def __init__(self, model_name: str):
            super().__init__()
            self._roles = {"fast": model_name, "strong": model_name}

    meta_a = {"model": "llama3.2:3b", "family": "llama", "same_family_judge": True}
    meta_b = {"model": "qwen2.5:7b", "family": "qwen", "same_family_judge": False}
    golden_file = tmp_path / "golden.jsonl"
    golden_file.write_text('{"id":"q1","query":"what is rrf?","unanswerable":false}\n')

    m1 = await prepare_run_manifest(
        run_dir=run_dir,
        golden_path=str(golden_file),
        arms_snap={"default": full_settings_snapshot()},
        judge_meta=meta_a,
        is_resume=False,
        sample_ids=["q1"],
        include_corpus=False,
    )
    assert m1["judge"] == meta_a
    assert len(m1["judge_history"]) == 1

    rows_a = await judge_arm("default", run_dir, NamedJudge("llama3.2:3b"), judge_meta=meta_a)
    assert rows_a[0]["judge"] == meta_a

    # Re-judge with stronger judge B: rows from judge A must be re-scored and manifest updated
    m2 = await prepare_run_manifest(
        run_dir=run_dir,
        golden_path=str(golden_file),
        arms_snap={"default": full_settings_snapshot()},
        judge_meta=meta_b,
        is_resume=False,
        include_corpus=False,
    )
    assert m2["judge"] == meta_b
    assert [h["model"] for h in m2["judge_history"]] == ["llama3.2:3b", "qwen2.5:7b"]
    assert m2["sample_ids"] == ["q1"]

    rows_b = await judge_arm("default", run_dir, NamedJudge("qwen2.5:7b"), judge_meta=meta_b)
    assert rows_b[0]["judge"] == meta_b


def test_mixed_judges_refused_by_aggregate_and_paired():
    row_a = {
        "id": "q1",
        "query": "q1",
        "unanswerable": False,
        "groundedness_judge": 1.0,
        "answer_relevance": 1.0,
        "context_relevance": 1.0,
        "judge": {"model": "llama3.2:3b", "family": "llama", "same_family_judge": True},
    }
    row_b = {
        "id": "q2",
        "query": "q2",
        "unanswerable": False,
        "groundedness_judge": 0.5,
        "answer_relevance": 1.0,
        "context_relevance": 1.0,
        "judge": {"model": "qwen2.5:7b", "family": "qwen", "same_family_judge": False},
    }
    with pytest.raises(ValueError, match="mixed judges"):
        aggregate_triad([row_a, row_b])
    with pytest.raises(ValueError, match="mixed judges"):
        paired_reflection_summary([row_a], [row_b])


def test_export_labels_refuses_mixed_judges_and_agreement_names_judge(tmp_path):
    run_id = "r_mixed"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "default.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "query": "q1",
                        "evidence": [{"n": 1, "title": "d1", "content": "c1"}],
                    }
                ),
                json.dumps(
                    {
                        "id": "q2",
                        "query": "q2",
                        "evidence": [{"n": 1, "title": "d2", "content": "c2"}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    llama_j = {"model": "llama3.2:3b", "family": "llama", "same_family_judge": True}
    qwen_j = {"model": "qwen2.5:7b", "family": "qwen", "same_family_judge": False}
    judged_path = run_dir / "default.judged.jsonl"
    judged_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "query": "q1",
                        "judge": llama_j,
                        "judge_claims": [{"claim": "c1", "supported": True}],
                    }
                ),
                json.dumps(
                    {
                        "id": "q2",
                        "query": "q2",
                        "judge": qwen_j,
                        "judge_claims": [{"claim": "c2", "supported": False}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mixed judges"):
        export_labels_for_run(
            run_id, n=2, seed=0, runs_root=str(tmp_path / "runs"), out_dir=str(tmp_path / "labels")
        )

    # Now make all rows from qwen2.5:7b -> export records judge & agreement report names it
    judged_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "query": "q1",
                        "judge": qwen_j,
                        "judge_claims": [{"claim": "c1", "supported": True}],
                    }
                ),
                json.dumps(
                    {
                        "id": "q2",
                        "query": "q2",
                        "judge": qwen_j,
                        "judge_claims": [{"claim": "c2", "supported": False}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    to_label, key_path = export_labels_for_run(
        run_id, n=2, seed=0, runs_root=str(tmp_path / "runs"), out_dir=str(tmp_path / "labels")
    )
    rows = [json.loads(line) for line in to_label.read_text(encoding="utf-8").splitlines()]
    key_map = {
        r["item_id"]: r["judge_supported"]
        for r in (json.loads(line) for line in key_path.read_text(encoding="utf-8").splitlines())
    }
    for r in rows:
        r["human_supported"] = key_map[r["item_id"]]
    to_label.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    agr = compute_judge_agreement(to_label, key_path)
    assert agr["judge"]["model"] == "qwen2.5:7b"
    _, md_path = write_reports("judge-agreement", agr, out_dir=str(tmp_path / "results"))
    assert "qwen2.5:7b" in md_path.read_text(encoding="utf-8")


async def test_resume_sample_drift_refused_and_no_sample_restores(tmp_path):
    golden_file = tmp_path / "golden.jsonl"
    golden_file.write_text('{"id":"q0","query":"q0","unanswerable":false}\n', encoding="utf-8")
    run_dir = tmp_path / "run_sample"
    arms = {"default": full_settings_snapshot()}
    judge = {"model": "qwen", "family": "qwen", "same_family_judge": False}

    m1 = await prepare_run_manifest(
        run_dir=run_dir,
        golden_path=str(golden_file),
        arms_snap=arms,
        judge_meta=judge,
        is_resume=False,
        sample_ids=["q0", "q1"],
        include_corpus=False,
    )
    assert m1["sample_ids"] == ["q0", "q1"]

    # Resuming without passing --sample (sample_ids=None) restores ["q0", "q1"] cleanly
    m2 = await prepare_run_manifest(
        run_dir=run_dir,
        golden_path=str(golden_file),
        arms_snap=arms,
        judge_meta=judge,
        is_resume=True,
        sample_ids=None,
        include_corpus=False,
    )
    assert m2["sample_ids"] == ["q0", "q1"]

    # Resuming with a different --sample (sample_ids=["q2", "q3"]) must fail
    with pytest.raises(SystemExit, match="sample_ids changed"):
        await prepare_run_manifest(
            run_dir=run_dir,
            golden_path=str(golden_file),
            arms_snap=arms,
            judge_meta=judge,
            is_resume=True,
            sample_ids=["q2", "q3"],
            include_corpus=False,
        )
