"""Abstention gate, model sentinel, and retrieval_confidence tests (no DB, no LLM)."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.agents.graph import build_graph
from app.agents.nodes.research import research_node
from app.agents.nodes.synthesizer import REFUSAL_MESSAGE
from app.agents.state import initial_state
from app.core.config import get_settings
from app.llm.client import LLMResult
from app.retrieval.pipeline import Evidence


class _RecordingRetriever:
    def __init__(self, rerank_score: float | None = 0.5, dense_sim: float = 0.6):
        self.rerank_score = rerank_score
        self.dense_sim = dense_sim
        self.queries: list[str] = []

    async def retrieve(self, query, flags=None):
        self.queries.append(query)
        scores = {"dense_similarity": self.dense_sim}
        if self.rerank_score is not None:
            scores["rerank"] = self.rerank_score
        return [
            Evidence(
                chunk_id=f"c{i}",
                document_id=f"d{i}",
                content=f"content {i}",
                title=f"doc-{i}",
                scores=dict(scores),
            )
            for i in range(3)
        ], {"fake_ms": 1}


class _SynthLLM:
    def __init__(self, synth_text: str = "Answer [1].", stream_chunks: list[str] | None = None):
        self.synth_text = synth_text
        self.stream_chunks = stream_chunks or [synth_text]
        self.calls: list[str] = []

    async def complete(self, role, system, user, *, json_mode=False, trace=None, node=""):
        self.calls.append(node)
        if node == "planner":
            return LLMResult(text='{"subqueries": ["sub1", "sub2"]}', model="fake", latency_ms=1)
        if node == "fact_checker":
            return LLMResult(
                text=(
                    '{"verdicts": [{"claim": "c", "supported": true, '
                    '"evidence_ids": [1], "reason": "ok"}]}'
                ),
                model="fake",
                latency_ms=1,
            )
        return LLMResult(text=self.synth_text, model="fake", latency_ms=1)

    async def stream(self, role, system, user, *, info=None):
        self.calls.append("synthesizer_stream")
        for chunk in self.stream_chunks:
            yield chunk
        if info is not None:
            info.model = "fake"
            info.input_tokens = 0
            info.output_tokens = len(self.stream_chunks)
            info.tokens_estimated = True

    def model_for(self, role):
        return "fake"


@pytest.fixture
def _enable_abstain(monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("ABSTAIN_ENABLED", "true")
    monkeypatch.setenv("ABSTAIN_MIN_RERANK_SCORE", "0.2")
    monkeypatch.setenv("ABSTAIN_MIN_DENSE_SIM", "0.5")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


async def test_confidence_gate_refuses_below_threshold(_enable_abstain):
    llm = _SynthLLM()
    retriever = _RecordingRetriever(rerank_score=-0.5)
    graph = build_graph(llm, retriever, checkpointer=MemorySaver(), refusal_min_evidence=3)
    res = await graph.ainvoke(initial_state("orig query"), {"configurable": {"thread_id": "g1"}})

    assert res["refused"] is True
    assert res["refusal_reason"] == "low_retrieval_confidence"
    assert res["answer"] == REFUSAL_MESSAGE
    assert res["citations"] == []
    assert res["retrieval_confidence"] == -0.5
    assert res["confidence_signal"] == "rerank"
    assert "synthesizer" not in llm.calls
    assert "fact_checker" not in llm.calls


async def test_confidence_gate_allows_above_threshold(_enable_abstain):
    llm = _SynthLLM()
    retriever = _RecordingRetriever(rerank_score=0.45)
    graph = build_graph(llm, retriever, checkpointer=MemorySaver(), refusal_min_evidence=3)
    res = await graph.ainvoke(initial_state("orig query"), {"configurable": {"thread_id": "g2"}})

    assert res["refused"] is False
    assert res["refusal_reason"] == ""
    assert res["answer"] == "Answer [1]."
    assert len(res["citations"]) == 3


async def test_confidence_gate_dense_signal_path(_enable_abstain):
    llm = _SynthLLM()
    retriever = _RecordingRetriever(rerank_score=None, dense_sim=0.35)
    graph = build_graph(llm, retriever, checkpointer=MemorySaver(), refusal_min_evidence=3)
    res = await graph.ainvoke(initial_state("orig query"), {"configurable": {"thread_id": "g3"}})

    assert res["refused"] is True
    assert res["refusal_reason"] == "low_retrieval_confidence"
    assert res["confidence_signal"] == "dense_similarity"
    assert res["retrieval_confidence"] == 0.35


@pytest.mark.parametrize(
    "sentinel",
    [
        "INSUFFICIENT_CONTEXT",
        "insufficient_context.",
        "  Insufficient_Context! \n",
        "INSUFFICIENT_CONTEXT\n\nThe evidence does not mention X.",
        "**INSUFFICIENT_CONTEXT**",
    ],
)
async def test_model_abstention_sentinel_complete(sentinel):
    llm = _SynthLLM(synth_text=sentinel)
    retriever = _RecordingRetriever(rerank_score=0.9)
    graph = build_graph(llm, retriever, checkpointer=MemorySaver(), refusal_min_evidence=3)
    res = await graph.ainvoke(initial_state("orig query"), {"configurable": {"thread_id": "s1"}})

    assert res["refused"] is True
    assert res["refusal_reason"] == "model_abstained"
    assert res["answer"] == REFUSAL_MESSAGE
    assert res["citations"] == []
    assert "fact_checker" not in llm.calls


async def test_normal_answer_with_space_insufficient_context_not_refused():
    llm = _SynthLLM(synth_text="The system refuses when there is insufficient context [1].")
    retriever = _RecordingRetriever(rerank_score=0.9)
    graph = build_graph(llm, retriever, checkpointer=MemorySaver(), refusal_min_evidence=3)
    res = await graph.ainvoke(initial_state("orig query"), {"configurable": {"thread_id": "s-ok"}})

    assert res["refused"] is False
    assert res["refusal_reason"] == ""
    assert "insufficient context" in res["answer"].lower()
    assert len(res["citations"]) == 3


async def test_model_abstention_sentinel_streamed():
    llm = _SynthLLM(stream_chunks=["  INSUFFICIENT_", "CONTEXT. "])
    retriever = _RecordingRetriever(rerank_score=0.9)
    graph = build_graph(llm, retriever, checkpointer=MemorySaver(), refusal_min_evidence=3)
    res = await graph.ainvoke(
        initial_state("orig query", stream_tokens=True),
        {"configurable": {"thread_id": "s2"}},
    )

    assert res["refused"] is True
    assert res["refusal_reason"] == "model_abstained"
    assert res["answer"] == REFUSAL_MESSAGE
    assert res["citations"] == []
    assert "fact_checker" not in llm.calls


async def test_round_0_includes_original_query_once_and_preserves_confidence():
    retriever = _RecordingRetriever(rerank_score=0.8)
    state = initial_state("orig query")
    state["subqueries"] = ["sub1", "orig query", "sub2"]
    upd0 = await research_node(state, retriever)

    assert retriever.queries.count("orig query") == 1
    assert upd0["retrieval_confidence"] == 0.8
    assert upd0["confidence_signal"] == "rerank"

    # Reflection round (reflection_count > 0) must keep round-0 confidence untouched.
    retriever2 = _RecordingRetriever(rerank_score=0.1)
    state_r1 = {
        **state,
        **upd0,
        "subqueries": ["followup"],
        "reflection_count": 1,
    }
    upd1 = await research_node(state_r1, retriever2)
    assert upd1["retrieval_confidence"] == 0.8
    assert upd1["confidence_signal"] == "rerank"
