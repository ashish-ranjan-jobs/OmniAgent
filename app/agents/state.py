"""Graph state schema (LangGraph TypedDict).

Every node returns a partial update; LangGraph merges. Trace entries are
appended immutably (new list per node) so checkpointed state stays consistent.
"""

from __future__ import annotations

from typing import TypedDict


class OmniAgentState(TypedDict, total=False):
    query: str
    subqueries: list[str]
    # Structured reflection feedback: failed claims + suggested subqueries.
    feedback: dict
    evidence: list[dict]  # serialized Evidence + subquery provenance
    retrieval_confidence: float | None
    confidence_signal: str
    draft: str
    refused: bool
    refusal_reason: str
    verdicts: list[dict]  # {claim, supported, evidence_ids, reason}
    unsupported_claims: list[str]
    reflection_count: int
    citations: list[dict]  # {n, title, document_id, chunk_id}
    answer: str
    trace: list[dict]  # per-LLM-call {node, model, latency_ms, tokens}
    stream_tokens: bool  # SSE route: emit synthesizer deltas as custom events
    error: str


def initial_state(query: str, *, stream_tokens: bool = False) -> dict:
    """Fresh run state. Every mutable key is reset explicitly so that reusing
    a thread_id never leaks a previous query's evidence/verdicts into a new
    one (LangGraph merges new input into the thread's checkpoint state)."""
    return {
        "query": query,
        "subqueries": [],
        "feedback": {},
        "evidence": [],
        "retrieval_confidence": None,
        "confidence_signal": "",
        "draft": "",
        "refused": False,
        "refusal_reason": "",
        "verdicts": [],
        "unsupported_claims": [],
        "reflection_count": 0,
        "citations": [],
        "answer": "",
        "trace": [],
        "stream_tokens": stream_tokens,
    }
