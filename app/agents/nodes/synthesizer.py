"""Synthesizer node: grounded draft with [n] citations, or a refusal."""

from __future__ import annotations

import inspect
import re
import time

from langgraph.config import get_stream_writer

from app.agents.prompts import SYNTHESIZER_SYSTEM
from app.agents.state import OmniAgentState
from app.core.config import get_settings
from app.core.logging import get_logger
from app.llm.client import LLMClient, StreamInfo

log = get_logger(__name__)

REFUSAL_MESSAGE = (
    "The retrieved evidence is insufficient to answer this question reliably, "
    "so no answer is provided rather than guessing from outside knowledge. "
    "Rephrase the question or ask about topics covered by the indexed documents."
)


def _is_abstention_sentinel(text: str) -> bool:
    cleaned = text.replace("*", "").replace("`", "")
    return bool(re.search(r"\bINSUFFICIENT_CONTEXT\b", cleaned, re.IGNORECASE))


async def synthesizer_node(
    state: OmniAgentState, llm: LLMClient, refusal_min_evidence: int
) -> dict:
    evidence = state.get("evidence") or []

    if len(evidence) < refusal_min_evidence:
        # Groundedness gate: refuse rather than hallucinate on thin evidence.
        log.info(
            "synthesizer_refused",
            reason="insufficient_evidence",
            evidence_count=len(evidence),
        )
        return {
            "draft": REFUSAL_MESSAGE,
            "refused": True,
            "refusal_reason": "insufficient_evidence",
        }

    s = get_settings()
    if s.abstain_enabled:
        conf = state.get("retrieval_confidence")
        sig = state.get("confidence_signal") or "rerank"
        threshold = (
            s.abstain_min_dense_sim if sig == "dense_similarity" else s.abstain_min_rerank_score
        )
        if conf is not None and conf < threshold:
            log.info(
                "synthesizer_refused",
                reason="low_retrieval_confidence",
                confidence=conf,
                signal=sig,
                threshold=threshold,
            )
            return {
                "draft": REFUSAL_MESSAGE,
                "refused": True,
                "refusal_reason": "low_retrieval_confidence",
            }

    blocks = "\n\n".join(
        f"[{i}] ({ev['title']})\n{ev['content']}" for i, ev in enumerate(evidence, 1)
    )
    user = (
        f"Question: {state['query']}\n\nEvidence:\n{blocks}\n\n"
        "Write a grounded answer citing evidence as [n]."
    )

    if state.get("stream_tokens"):
        # SSE path: stream the draft live as custom graph events.
        draft, trace_acc = await _stream_draft(llm, user)
    else:
        trace_acc: list = []
        result = await llm.complete(
            "strong", SYNTHESIZER_SYSTEM, user, trace=trace_acc, node="synthesizer"
        )
        draft = result.text

    if _is_abstention_sentinel(draft):
        log.info("synthesizer_refused", reason="model_abstained")
        return {
            "draft": REFUSAL_MESSAGE,
            "refused": True,
            "refusal_reason": "model_abstained",
            "trace": (state.get("trace") or []) + trace_acc,
        }

    log.info("synthesizer_done", draft_len=len(draft))
    return {
        "draft": draft,
        "refused": False,
        "refusal_reason": "",
        "trace": (state.get("trace") or []) + trace_acc,
    }


async def _stream_draft(llm: LLMClient, user: str) -> tuple[str, list[dict]]:
    """Stream the draft token by token, emitting each delta via the custom
    stream writer (consumed as SSE `token` events); returns (draft, trace)."""
    try:
        writer = get_stream_writer()
    except Exception:
        writer = None
    start = time.perf_counter()
    parts: list[str] = []
    info = StreamInfo(model=llm.model_for("strong"))
    accepts_info = "info" in inspect.signature(llm.stream).parameters
    stream_iter = (
        llm.stream("strong", SYNTHESIZER_SYSTEM, user, info=info)
        if accepts_info
        else llm.stream("strong", SYNTHESIZER_SYSTEM, user)
    )
    async for token in stream_iter:
        parts.append(token)
        if writer is not None:
            writer({"node": "synthesizer", "text": token})
    used_model = info.model or llm.model_for("strong")
    if info.output_tokens is not None and not info.tokens_estimated:
        entry: dict = {
            "node": "synthesizer",
            "model": used_model,
            "latency_ms": int((time.perf_counter() - start) * 1000),
            "input_tokens": info.input_tokens or 0,
            "output_tokens": info.output_tokens,
        }
    else:
        entry = {
            "node": "synthesizer",
            "model": used_model,
            "latency_ms": int((time.perf_counter() - start) * 1000),
            "input_tokens": 0,
            "output_tokens": info.output_tokens if info.output_tokens is not None else len(parts),
            "tokens_estimated": True,
        }
    return "".join(parts).strip(), [entry]
