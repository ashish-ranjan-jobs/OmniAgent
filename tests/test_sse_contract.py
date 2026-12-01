"""SSE contract tests: error + done on every failure path, and stream fallback."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver
from openai import APIConnectionError, APIStatusError

from app.agents.graph import build_graph
from app.api import routes
from app.api.routes import ResearchRequest, research_stream
from app.llm.client import LLMClient, LLMResult
from app.retrieval.pipeline import Evidence

PASS_ALL = (
    '{"verdicts": [{"claim": "c", "supported": true, '
    '"evidence_ids": [1], "reason": "stated"}]}'
)


def _parse_sse(chunks: list[str]) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for raw in chunks:
        event_name = ""
        data_json = "{}"
        for line in raw.strip().splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_json = line[len("data: ") :]
        events.append((event_name, json.loads(data_json)))
    return events


async def _collect_sse(monkeypatch, graph) -> list[tuple[str, dict]]:
    async def fake_get_graph():
        return graph

    monkeypatch.setattr(routes, "get_graph", fake_get_graph)
    resp = await research_stream(ResearchRequest(query="what is rrf?"))
    chunks = [chunk async for chunk in resp.body_iterator]
    return _parse_sse(chunks)


def _conn_error() -> APIConnectionError:
    return APIConnectionError(request=httpx.Request("POST", "http://localhost/v1/chat/completions"))


def _status_error(status: int = 400) -> APIStatusError:
    req = httpx.Request("POST", "http://localhost/v1/chat/completions")
    resp = httpx.Response(status_code=status, request=req)
    return APIStatusError("bad request", response=resp, body=None)


class _FakeRetriever:
    async def retrieve(self, query, flags=None):
        return [
            Evidence(
                chunk_id=f"c{i}",
                document_id=f"d{i}",
                content=f"content {i}",
                title=f"doc-{i}",
                scores={"rerank": 1.0 - i * 0.1},
            )
            for i in range(3)
        ], {"fake_ms": 1}


class _GraphLLM(LLMClient):
    """LLMClient subclass that serves deterministic planner/fact-checker completions
    and delegates stream() to the real LLMClient.stream() implementation."""

    def __init__(self, primary, fallback=None):
        super().__init__(primary=primary, fallback=fallback)

    async def complete(self, role, system, user, *, json_mode=False, trace=None, node=""):
        if trace is not None:
            trace.append(
                {
                    "node": node,
                    "model": self.model_for(role),
                    "latency_ms": 1,
                    "input_tokens": 1,
                    "output_tokens": 1,
                }
            )
        if node == "planner":
            return LLMResult(text='{"subqueries": ["q1"]}', model="fake", latency_ms=1)
        if node == "fact_checker":
            return LLMResult(text=PASS_ALL, model="fake", latency_ms=1)
        return LLMResult(text="Draft [1].", model="fake", latency_ms=1)


def _stream_client(chunks: list[object], *, raise_on_create: Exception | None = None):
    async def create(**kwargs):
        if raise_on_create is not None:
            raise raise_on_create

        async def gen():
            for item in chunks:
                if isinstance(item, Exception):
                    raise item
                yield item

        return gen()

    return NS(chat=NS(completions=NS(create=create)))


def _delta(text: str):
    return NS(choices=[NS(delta=NS(content=text))], usage=None)


def _usage_chunk(prompt_tokens: int, completion_tokens: int):
    return NS(
        choices=[],
        usage=NS(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


async def test_sse_success_contract(monkeypatch):
    primary = _stream_client([_delta("Hel"), _delta("lo [1]."), _usage_chunk(12, 4)])
    llm = _GraphLLM(primary=primary, fallback=None)
    graph = build_graph(llm, _FakeRetriever(), checkpointer=MemorySaver(), refusal_min_evidence=3)

    events = await _collect_sse(monkeypatch, graph)
    names = [name for name, _ in events]
    assert names == [
        "node",  # planner
        "node",  # research
        "token",
        "token",
        "node",  # synthesizer
        "node",  # fact_checker
        "node",  # finalize
        "result",
        "done",
    ]
    result_payload = events[-2][1]
    synth_trace = [t for t in result_payload["trace"] if t["node"] == "synthesizer"][0]
    assert synth_trace["input_tokens"] == 12
    assert synth_trace["output_tokens"] == 4
    assert "tokens_estimated" not in synth_trace


async def test_sse_stream_connection_error_emits_error_then_done(monkeypatch):
    primary = _stream_client([], raise_on_create=_conn_error())
    llm = _GraphLLM(primary=primary, fallback=None)
    graph = build_graph(llm, _FakeRetriever(), checkpointer=MemorySaver(), refusal_min_evidence=3)

    events = await _collect_sse(monkeypatch, graph)
    assert [name for name, _ in events[-2:]] == ["error", "done"]
    assert events[-2][1]["code"] == "llm_unavailable"


async def test_sse_node_runtime_error_emits_internal_error_then_done(monkeypatch):
    class BoomGraph:
        async def astream(self, *args, **kwargs):
            yield ("updates", {"planner": {"subqueries": ["q1"]}})
            raise RuntimeError("secret db password leaked")

    events = await _collect_sse(monkeypatch, BoomGraph())
    assert [name for name, _ in events] == ["node", "error", "done"]
    assert events[1][1] == {"code": "internal", "detail": "internal error"}


async def test_sse_stream_fallback_before_first_token(monkeypatch):
    primary = _stream_client([], raise_on_create=_conn_error())
    fallback = _stream_client([_delta("From "), _delta("fallback [1].")])
    llm = _GraphLLM(primary=primary, fallback=fallback)
    llm._fallback_model = "gpt-4o-mini"
    graph = build_graph(llm, _FakeRetriever(), checkpointer=MemorySaver(), refusal_min_evidence=3)

    events = await _collect_sse(monkeypatch, graph)
    tokens = [payload["text"] for name, payload in events if name == "token"]
    assert tokens == ["From ", "fallback [1]."]
    assert [name for name, _ in events[-2:]] == ["result", "done"]
    result_payload = events[-2][1]
    synth_trace = [t for t in result_payload["trace"] if t["node"] == "synthesizer"][0]
    assert synth_trace["model"] == "gpt-4o-mini"
    assert synth_trace["tokens_estimated"] is True
    assert synth_trace["output_tokens"] == 2


async def test_sse_stream_no_fallback_after_first_token(monkeypatch):
    primary = _stream_client([_delta("partial"), _conn_error()])
    fallback = _stream_client([_delta("should not run")])
    llm = _GraphLLM(primary=primary, fallback=fallback)
    llm._fallback_model = "gpt-4o-mini"
    graph = build_graph(llm, _FakeRetriever(), checkpointer=MemorySaver(), refusal_min_evidence=3)

    events = await _collect_sse(monkeypatch, graph)
    tokens = [payload["text"] for name, payload in events if name == "token"]
    assert tokens == ["partial"]
    assert [name for name, _ in events[-2:]] == ["error", "done"]
    assert events[-2][1]["code"] == "llm_unavailable"


async def test_sse_stream_retries_without_stream_options_on_status_error():
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        if "stream_options" in kwargs:
            raise _status_error(400)

        async def gen():
            yield _delta("ok")

        return gen()

    primary = NS(chat=NS(completions=NS(create=create)))
    llm = LLMClient(primary=primary, fallback=None)
    tokens = [t async for t in llm.stream("strong", "sys", "usr")]
    assert tokens == ["ok"]
    assert len(calls) == 2
    assert "stream_options" in calls[0]
    assert "stream_options" not in calls[1]


async def test_sse_cancelled_error_emits_nothing(monkeypatch):
    class CancelledGraph:
        async def astream(self, *args, **kwargs):
            yield ("updates", {"planner": {"subqueries": ["q1"]}})
            raise asyncio.CancelledError()

    async def fake_get_graph():
        return CancelledGraph()

    monkeypatch.setattr(routes, "get_graph", fake_get_graph)
    resp = await research_stream(ResearchRequest(query="what is rrf?"))
    emitted: list[str] = []
    with pytest.raises(asyncio.CancelledError):
        async for chunk in resp.body_iterator:
            emitted.append(chunk)
    events = _parse_sse(emitted)
    assert [name for name, _ in events] == ["node"]
