"""Generation stage: run the agent graph per golden item and stream to JSONL."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import func, select

from app.agents.state import initial_state
from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import Chunk, Document
from app.db.session import get_sessionmaker
from app.llm.client import LLMUnavailableError, build_judge_client

log = get_logger(__name__)


def _git_info() -> dict:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return {"sha": sha, "dirty": dirty}
    except Exception:
        return {"sha": "unknown", "dirty": False}


def _host_info() -> dict:
    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    ram_gb: float | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gb = round(kb / (1024 * 1024), 2)
                break
    return {
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "ram_gb": ram_gb,
    }


def _file_sha256(path: str | Path) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


async def corpus_fingerprint() -> dict | None:
    """Compute document count, chunk count, and sha256 over sorted chunk content hashes."""
    try:
        sm = get_sessionmaker()
        async with sm() as session:
            doc_count = (await session.execute(select(func.count(Document.id)))).scalar_one()
            hashes = (
                await session.execute(
                    select(Chunk.content_hash).order_by(Chunk.content_hash)
                )
            ).scalars().all()
        h = hashlib.sha256()
        for ch in hashes:
            h.update(ch.encode("utf-8"))
            h.update(b"\n")
        return {
            "documents": int(doc_count),
            "chunks": len(hashes),
            "sha256": h.hexdigest(),
        }
    except Exception:
        return None


async def build_manifest(
    *,
    golden_path: str,
    arms: dict[str, dict] | None = None,
    judge_meta: dict | None = None,
    include_corpus: bool = True,
) -> dict:
    """Build the run manifest embedding git, host, models, settings, golden & corpus."""
    s = get_settings()
    if judge_meta is None:
        _, judge_meta = build_judge_client()
    corpus = await corpus_fingerprint() if include_corpus else None
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git": _git_info(),
        "host": _host_info(),
        "generator": {
            "fast_model": s.llm_fast_model,
            "strong_model": s.llm_model,
            "family": s.llm_family,
        },
        "judge": judge_meta,
        "arms": arms
        or {
            "default": {
                "retrieval_top_k": s.retrieval_top_k,
                "fusion_top_n": s.fusion_top_n,
                "rrf_k": s.rrf_k,
                "rerank_top_k": s.rerank_top_k,
                "hybrid_enabled": s.hybrid_enabled,
                "rerank_enabled": s.rerank_enabled,
                "max_reflections": s.max_reflections,
                "refusal_min_evidence": s.refusal_min_evidence,
                "abstain_enabled": s.abstain_enabled,
                "abstain_min_rerank_score": s.abstain_min_rerank_score,
                "abstain_min_dense_sim": s.abstain_min_dense_sim,
            }
        },
        "golden": {
            "path": golden_path,
            "sha256": _file_sha256(golden_path),
        },
        "corpus": corpus,
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def latest_by_id(rows: list[dict]) -> dict[str, dict]:
    """Collapse a JSONL log (which may have retries) to the latest record per item id."""
    out: dict[str, dict] = {}
    for row in rows:
        item_id = row.get("id") or row.get("query")
        if item_id:
            out[item_id] = row
    return out


async def generate_arm(
    arm_name: str,
    golden: list[dict],
    *,
    graph,
    run_dir: Path,
    max_item_retries: int = 2,
) -> list[dict]:
    """Run the graph for every golden item under `arm_name`, appending to JSONL.

    Resumes cleanly: skips items already recorded without error, and retries
    errored items up to `max_item_retries` times.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / f"{arm_name}.jsonl"
    existing_rows = read_jsonl(out_path)
    attempt_counts: dict[str, int] = {}
    succeeded: dict[str, dict] = {}
    for row in existing_rows:
        item_id = row.get("id") or row.get("query")
        if not item_id:
            continue
        if row.get("error"):
            attempt_counts[item_id] = attempt_counts.get(item_id, 0) + 1
        else:
            succeeded[item_id] = row

    with out_path.open("a", encoding="utf-8") as fh:
        for idx, item in enumerate(golden):
            item_id = item.get("id") or f"item-{idx}"
            if item_id in succeeded:
                continue
            prior_errors = attempt_counts.get(item_id, 0)
            if prior_errors >= max_item_retries:
                continue

            retries_left = max_item_retries - prior_errors
            record: dict | None = None
            for attempt in range(retries_left):
                t0 = time.perf_counter()
                try:
                    result = await graph.ainvoke(
                        initial_state(item["query"]),
                        {"configurable": {"thread_id": f"{arm_name}-{item_id}-{attempt}"}},
                    )
                    elapsed = round((time.perf_counter() - t0) * 1000, 1)
                    trace = result.get("trace") or []
                    llm_entries = [t for t in trace if t.get("model")]
                    evidence = [
                        {
                            "n": i,
                            "chunk_id": ev.get("chunk_id"),
                            "document_id": ev.get("document_id"),
                            "title": ev.get("title"),
                            "content": ev.get("content"),
                            "scores": ev.get("scores"),
                        }
                        for i, ev in enumerate(result.get("evidence") or [], 1)
                    ]
                    record = {
                        "id": item_id,
                        "query": item["query"],
                        "unanswerable": bool(item.get("unanswerable")),
                        "arm": arm_name,
                        "answer": result.get("answer", ""),
                        "refused": bool(result.get("refused")),
                        "refusal_reason": result.get("refusal_reason", ""),
                        "retrieval_confidence": result.get("retrieval_confidence"),
                        "evidence": evidence,
                        "self_verdicts": result.get("verdicts") or [],
                        "reflection_count": result.get("reflection_count", 0),
                        "llm_calls": len(llm_entries),
                        "tokens_in": sum(t.get("input_tokens", 0) for t in llm_entries),
                        "tokens_out": sum(t.get("output_tokens", 0) for t in llm_entries),
                        "latency_ms": elapsed,
                        "error": None,
                    }
                    break
                except LLMUnavailableError as exc:
                    elapsed = round((time.perf_counter() - t0) * 1000, 1)
                    record = {
                        "id": item_id,
                        "query": item["query"],
                        "unanswerable": bool(item.get("unanswerable")),
                        "arm": arm_name,
                        "answer": "",
                        "refused": False,
                        "refusal_reason": "",
                        "retrieval_confidence": None,
                        "evidence": [],
                        "self_verdicts": [],
                        "reflection_count": 0,
                        "llm_calls": 0,
                        "tokens_in": 0,
                        "tokens_out": 0,
                        "latency_ms": elapsed,
                        "error": str(exc),
                    }
                    fh.write(json.dumps(record) + "\n")
                    fh.flush()
                    log.warning(
                        "generate_item_error",
                        arm=arm_name,
                        id=item_id,
                        attempt=attempt + 1,
                        error=str(exc),
                    )
            if record is not None and record.get("error") is None:
                fh.write(json.dumps(record) + "\n")
                fh.flush()
                log.info("generate_item_done", arm=arm_name, id=item_id)

    return list(latest_by_id(read_jsonl(out_path)).values())
