"""Independent LLM-as-judge scoring over generated run JSONL files."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.core.logging import get_logger
from app.eval.generate import latest_by_id, read_jsonl
from app.llm.client import LLMClient, coerce_bool, parse_json

log = get_logger(__name__)

TERMINAL_JUDGE_ERRORS = frozenset(
    {"no_evidence", "missing_answer_or_evidence", "empty_answer"}
)

TRIAD_CONTEXT = (
    "You judge retrieval quality. Given a question and numbered passages, "
    "rate each passage 1 if it helps answer the question else 0. "
    'Respond ONLY with JSON: {"relevance": [1, 0, ...]}'
)
TRIAD_GROUNDED = (
    "You are a strict groundedness judge. Given an answer and numbered "
    "evidence, extract each claim in the answer and decide if the evidence "
    "directly supports it. A claim is supported ONLY if the evidence states "
    'it explicitly. Respond ONLY with JSON: '
    '{"claims": [{"claim": "...", "supported": true}]}'
)
TRIAD_ANSWER = (
    "You judge answer quality. Given a question and an answer, decide if the "
    "answer actually addresses the question (not just topic-adjacent text). "
    'Respond ONLY with JSON: {"relevant": true}'
)


async def _call_and_parse(
    judge_llm: LLMClient,
    system: str,
    user: str,
    validator,
) -> tuple[object | None, str | None]:
    """Call judge once, and on parse failure retry once with a repair prompt."""
    for attempt in range(2):
        prompt = user
        if attempt == 1:
            prompt = (
                f"{user}\n\nYour previous output was invalid JSON or missed required keys. "
                "Respond ONLY with valid JSON matching the exact schema."
            )
        try:
            resp = await judge_llm.complete("strong", system, prompt, json_mode=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        data = parse_json(resp.text)
        parsed = validator(data)
        if parsed is not None:
            return parsed, None
    return None, "unparseable_judge_output"


def _validate_context(data: object, n_passages: int) -> list[int] | None:
    if not isinstance(data, dict):
        return None
    rel = data.get("relevance")
    if not isinstance(rel, list) or len(rel) != n_passages:
        return None
    parsed: list[int] = []
    for x in rel:
        b = coerce_bool(x)
        if b is None:
            return None
        parsed.append(1 if b else 0)
    return parsed


def _validate_grounded(data: object) -> list[dict] | None:
    if not isinstance(data, dict):
        return None
    claims = data.get("claims")
    if not isinstance(claims, list) or not claims:
        return None
    out: list[dict] = []
    for c in claims:
        if not isinstance(c, dict) or not c.get("claim") or "supported" not in c:
            continue
        sup = coerce_bool(c.get("supported"))
        if sup is None:
            return None
        out.append({"claim": str(c["claim"]), "supported": sup})
    return out if out else None


def _validate_answer(data: object) -> bool | None:
    if not isinstance(data, dict) or "relevant" not in data:
        return None
    return coerce_bool(data["relevant"])


def _self_groundedness(row: dict) -> float | None:
    verdicts = row.get("self_verdicts") or []
    if not verdicts:
        return None
    return round(sum(1 for v in verdicts if v.get("supported")) / len(verdicts), 3)


def _judge_stamp(judge_llm: LLMClient, judge_meta: dict | None) -> dict:
    if judge_meta is not None:
        return {
            "model": judge_meta.get("model") or judge_llm.model_for("strong"),
            "family": judge_meta.get("family"),
            "same_family_judge": judge_meta.get("same_family_judge"),
        }
    return {
        "model": judge_llm.model_for("strong"),
        "family": "unknown",
        "same_family_judge": None,
    }


async def judge_item(
    judge_llm: LLMClient,
    row: dict,
    *,
    judge_meta: dict | None = None,
) -> dict:
    """Score one generated run row with the independent judge."""
    stamp = _judge_stamp(judge_llm, judge_meta)
    base = {
        "id": row.get("id"),
        "query": row["query"],
        "arm": row.get("arm", "default"),
        "unanswerable": bool(row.get("unanswerable")),
        "refused": bool(row.get("refused")),
        "refusal_reason": row.get("refusal_reason", ""),
        "reflection_count": row.get("reflection_count", 0),
        "latency_ms": row.get("latency_ms", 0.0),
        "error": row.get("error"),
        "judge": stamp,
        "judge_errors": {},
    }
    if row.get("error"):
        return base

    if base["unanswerable"]:
        base["correct_refusal"] = base["refused"]
        return base

    # Answerable item
    if base["refused"]:
        base["false_refusal"] = True
        return base

    base["false_refusal"] = False
    base["groundedness_self"] = _self_groundedness(row)

    evidence = row.get("evidence") or []
    answer = row.get("answer") or ""

    # 1. Context relevance
    if evidence:
        blocks = "\n".join(
            f"[{ev.get('n', i)}] {(ev.get('content') or '')[:300]}"
            for i, ev in enumerate(evidence, 1)
        )
        n_passages = len(evidence)
        rel_list, err = await _call_and_parse(
            judge_llm,
            TRIAD_CONTEXT,
            f"Question: {row['query']}\nPassages ({n_passages} total):\n{blocks}",
            lambda d, n=n_passages: _validate_context(d, n),
        )
        if err:
            base["judge_errors"]["context_relevance"] = err
        else:
            base["context_relevance"] = round(sum(rel_list) / len(rel_list), 3)
    else:
        base["judge_errors"]["context_relevance"] = "no_evidence"

    # 2. Groundedness (judge)
    if answer and evidence:
        blocks = "\n".join(
            f"[{ev.get('n', i)}] {ev.get('content') or ''}"
            for i, ev in enumerate(evidence, 1)
        )
        claims, err = await _call_and_parse(
            judge_llm,
            TRIAD_GROUNDED,
            f"Answer:\n{answer}\n\nEvidence:\n{blocks}",
            _validate_grounded,
        )
        if err:
            base["judge_errors"]["groundedness_judge"] = err
        else:
            base["judge_claims"] = claims
            base["groundedness_judge"] = round(
                sum(1 for c in claims if c["supported"]) / len(claims), 3
            )
    else:
        base["judge_errors"]["groundedness_judge"] = "missing_answer_or_evidence"

    # 3. Answer relevance
    if answer:
        ans_rel, err = await _call_and_parse(
            judge_llm,
            TRIAD_ANSWER,
            f"Question: {row['query']}\nAnswer: {answer[:600]}",
            _validate_answer,
        )
        if err:
            base["judge_errors"]["answer_relevance"] = err
        else:
            base["answer_relevance"] = 1.0 if ans_rel else 0.0
    else:
        base["judge_errors"]["answer_relevance"] = "empty_answer"

    return base


async def judge_arm(
    arm_name: str,
    run_dir: Path,
    judge_llm: LLMClient,
    *,
    judge_meta: dict | None = None,
) -> list[dict]:
    """Score `<arm>.jsonl` and write `<arm>.judged.jsonl`, resuming if present.

    Re-scores any row previously judged by a different judge model or family.
    """
    stamp = _judge_stamp(judge_llm, judge_meta)
    in_path = run_dir / f"{arm_name}.jsonl"
    out_path = run_dir / f"{arm_name}.judged.jsonl"
    gen_rows = list(latest_by_id(read_jsonl(in_path)).values())
    existing_judged = latest_by_id(read_jsonl(out_path))

    with out_path.open("a", encoding="utf-8") as fh:
        for row in gen_rows:
            item_id = row.get("id") or row.get("query")
            prev = existing_judged.get(item_id)
            if prev is not None and not prev.get("error"):
                prev_judge = prev.get("judge") or {}
                same_judge = (
                    prev_judge.get("model") == stamp["model"]
                    and prev_judge.get("family") == stamp["family"]
                )
                prev_errs = set((prev.get("judge_errors") or {}).values())
                if same_judge and prev_errs.issubset(TERMINAL_JUDGE_ERRORS):
                    continue
            scored = await judge_item(judge_llm, row, judge_meta=stamp)
            fh.write(json.dumps(scored) + "\n")
            fh.flush()
            log.info("judge_item_done", arm=arm_name, id=item_id, judge=stamp["model"])

    return list(latest_by_id(read_jsonl(out_path)).values())
