"""Evaluation harness CLI (see docs/EVALUATION.md for methodology).

Modes:
  --mode ablation           Retrieval quality per stage (dense -> +bm25 -> +rerank):
                            recall@5, MRR, p50/p95 latency, category breakdown.
  --mode triad              Generate one arm, judge with independent judge, write report.
  --mode reflection         Two-arm paired eval (MAX_REFLECTIONS=0 vs configured budget),
                            judged independently, with bootstrap 95% CIs.
  --mode abstention-curve   Sweep confidence thresholds over golden v2 (retrieval only).
  --mode export-labels      Export stratified 50/50 claim sample for blind human labelling.
  --mode judge-agreement    Compute Cohen's kappa + CI against human labels.
  --mode ragas              Optional RAGAS >= 0.2 scoring on an existing run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

from app.agents.graph import build_graph
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db.session import get_engine
from app.eval.generate import (
    build_manifest,
    check_manifest_drift,
    full_settings_snapshot,
    generate_arm,
    generate_paired_arms,
    latest_by_id,
    read_jsonl,
)
from app.eval.golden import load_golden, stratified_sample
from app.eval.judge import judge_arm
from app.eval.report import (  # noqa: F401 - re-exported for tests/callers
    aggregate_triad,
    assert_single_judge,
    avg_reflections,
    normalize_legacy_v1_rows,
    paired_reflection_summary,
    reflection_delta,
    write_reports,
)
from app.eval.stats import auroc, cohens_kappa
from app.llm.client import LLMClient, build_judge_client, coerce_bool
from app.retrieval.pipeline import RetrievalPipeline, RetrievalStageFlags

log = get_logger(__name__)

ARMS = [
    ("dense", RetrievalStageFlags(dense=True, bm25=False, rerank=False)),
    ("dense+bm25", RetrievalStageFlags(dense=True, bm25=True, rerank=False)),
    ("dense+bm25+rerank", RetrievalStageFlags(dense=True, bm25=True, rerank=True)),
]


def recall_at_k(expected: set[str], got: list[str], k: int) -> float:
    if not expected:
        return 0.0
    hits = len(expected & set(got[:k]))
    return hits / len(expected)


def mrr(expected: set[str], got: list[str]) -> float:
    for rank, title in enumerate(got, start=1):
        if title in expected:
            return 1.0 / rank
    return 0.0


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(int(p * len(sorted_vals)), len(sorted_vals) - 1)
    return round(sorted_vals[idx], 1)


async def run_ablation(golden: list[dict]) -> dict:
    retriever = RetrievalPipeline()
    results: dict[str, dict] = {}
    by_category: dict[str, dict[str, dict]] = {}
    for arm_name, flags in ARMS:
        recalls, mrrs, latencies = [], [], []
        cat_buckets: dict[str, tuple[list[float], list[float]]] = {}
        for item in golden:
            if item.get("unanswerable"):
                continue
            t0 = time.perf_counter()
            evidence, _ = await retriever.retrieve(item["query"], flags)
            latencies.append((time.perf_counter() - t0) * 1000)
            titles = [ev.title for ev in evidence]
            expected = set(item["expected_docs"])
            r5 = recall_at_k(expected, titles, 5)
            m = mrr(expected, titles)
            recalls.append(r5)
            mrrs.append(m)
            cat = item.get("category") or "uncategorized"
            cr, cm = cat_buckets.setdefault(cat, ([], []))
            cr.append(r5)
            cm.append(m)
        sorted_lat = sorted(latencies)
        results[arm_name] = {
            "recall@5": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
            "mrr": round(sum(mrrs) / len(mrrs), 4) if mrrs else 0.0,
            "p50_latency_ms": _percentile(sorted_lat, 0.50),
            "p95_latency_ms": _percentile(sorted_lat, 0.95),
            "n": len(recalls),
        }
        by_category[arm_name] = {
            cat: {
                "recall@5": round(sum(cr) / len(cr), 4),
                "mrr": round(sum(cm) / len(cm), 4),
                "n": len(cr),
            }
            for cat, (cr, cm) in sorted(cat_buckets.items())
        }
        log.info("ablation_arm_done", arm=arm_name, **results[arm_name])
    return {"arms": results, "by_category": by_category}


def compute_abstention_curve(scored_items: list[dict]) -> dict:
    """Pure function: sweep confidence thresholds over (unanswerable, confidence) rows."""
    ans = [
        x["confidence"]
        for x in scored_items
        if not x["unanswerable"] and x["confidence"] is not None
    ]
    unans = [
        x["confidence"]
        for x in scored_items
        if x["unanswerable"] and x["confidence"] is not None
    ]
    auc = auroc(ans, unans)

    thresholds = sorted(
        {round(x["confidence"], 4) for x in scored_items if x["confidence"] is not None}
    )
    curve: list[dict] = []
    best_thresh: float | None = None
    best_ans_rate = -1.0

    for th in thresholds:
        ans_kept = sum(1 for c in ans if c >= th)
        unans_refused = sum(1 for c in unans if c < th)
        ans_rate = round(ans_kept / len(ans), 4) if ans else 0.0
        ref_acc = round(unans_refused / len(unans), 4) if unans else 0.0
        curve.append(
            {
                "threshold": th,
                "answer_rate": ans_rate,
                "refusal_accuracy": ref_acc,
            }
        )
        if ref_acc >= 0.8 and ans_rate > best_ans_rate:
            best_ans_rate = ans_rate
            best_thresh = th

    signals = {x.get("signal") for x in scored_items if x.get("signal")}
    return {
        "confidence_signal": next(iter(signals), "unknown"),
        "auroc": auc,
        "recommended_threshold": best_thresh,
        "recommended_answer_rate": best_ans_rate if best_thresh is not None else None,
        "curve": curve,
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
    }


async def run_abstention_curve(golden: list[dict]) -> dict:
    retriever = RetrievalPipeline()
    scored_items: list[dict] = []
    for item in golden:
        evidence, _ = await retriever.retrieve(item["query"])
        rerank_vals = [
            float(ev.scores["rerank"])
            for ev in evidence
            if (ev.scores or {}).get("rerank") is not None
        ]
        if rerank_vals:
            conf = max(rerank_vals)
            sig = "rerank"
        elif evidence:
            conf = max(float((ev.scores or {}).get("dense_similarity", 0.0)) for ev in evidence)
            sig = "dense_similarity"
        else:
            conf = None
            sig = "none"
        scored_items.append(
            {
                "id": item.get("id"),
                "unanswerable": bool(item.get("unanswerable")),
                "confidence": conf,
                "signal": sig,
            }
        )
    return compute_abstention_curve(scored_items)


def export_labels_for_run(
    run_id: str,
    *,
    n: int = 100,
    seed: int = 0,
    runs_root: str = "evals/runs",
    out_dir: str = "evals/human_labels",
) -> tuple[Path, Path]:
    """Sample claim-level judge verdicts stratified 50/50 without leaking judge labels."""
    run_dir = Path(runs_root) / run_id
    judged_files = sorted(run_dir.glob("*.judged.jsonl"))
    if not judged_files:
        raise FileNotFoundError(f"No *.judged.jsonl files found in {run_dir}")

    # Load evidence lookup from corresponding generation files
    ev_by_item: dict[tuple[str, str], list[dict]] = {}
    for jf in judged_files:
        arm = jf.name.replace(".judged.jsonl", "")
        gen_path = run_dir / f"{arm}.jsonl"
        for row in latest_by_id(read_jsonl(gen_path)).values():
            ev_by_item[(arm, str(row.get("id") or row.get("query")))] = row.get("evidence") or []

    all_judged_rows: list[dict] = []
    rows_by_arm: list[tuple[str, list[dict]]] = []
    for jf in judged_files:
        arm = jf.name.replace(".judged.jsonl", "")
        rows = list(latest_by_id(read_jsonl(jf)).values())
        rows_by_arm.append((arm, rows))
        all_judged_rows.extend(rows)

    judge_meta = assert_single_judge(all_judged_rows)
    if judge_meta is None:
        manifest_path = run_dir / "manifest.json"
        if manifest_path.exists():
            judge_meta = json.loads(manifest_path.read_text(encoding="utf-8")).get("judge")

    pos_pool: list[dict] = []
    neg_pool: list[dict] = []
    for arm, rows in rows_by_arm:
        for row in rows:
            item_id = str(row.get("id") or row.get("query"))
            evidence = ev_by_item.get((arm, item_id), [])
            for c_idx, c in enumerate(row.get("judge_claims") or []):
                supported = coerce_bool(c.get("supported"))
                if supported is None:
                    raise ValueError(
                        f"Invalid judge supported value for {arm}:{item_id}: {c.get('supported')!r}"
                    )
                entry = {
                    "item_id": f"{arm}:{item_id}:c{c_idx}",
                    "claim": c["claim"],
                    "evidence": [
                        {
                            "n": ev.get("n", i),
                            "title": ev.get("title"),
                            "content": ev.get("content"),
                        }
                        for i, ev in enumerate(evidence, 1)
                    ],
                    "supported": supported,
                }
                if entry["supported"]:
                    pos_pool.append(entry)
                else:
                    neg_pool.append(entry)

    rng = random.Random(seed)
    rng.shuffle(pos_pool)
    rng.shuffle(neg_pool)
    half = n // 2
    pos_sel = pos_pool[:half]
    neg_sel = neg_pool[: n - half]
    selected = pos_sel + neg_sel
    rng.shuffle(selected)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    to_label_path = out / f"to_label_{run_id}.jsonl"
    key_path = out / f"key_{run_id}.jsonl"

    meta = {
        "run_id": run_id,
        "judge": judge_meta,
        "requested_n": n,
        "actual_n": len(selected),
        "positive_count": len(pos_sel),
        "negative_count": len(neg_sel),
        "positive_available": len(pos_pool),
        "negative_available": len(neg_pool),
    }
    if len(pos_sel) < half or len(neg_sel) < (n - half):
        log.warning("export_labels_short_stratum", **meta)
    (out / f"key_{run_id}.meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    with to_label_path.open("w", encoding="utf-8") as lf, key_path.open(
        "w", encoding="utf-8"
    ) as kf:
        for e in selected:
            lf.write(
                json.dumps(
                    {
                        "item_id": e["item_id"],
                        "claim": e["claim"],
                        "evidence": e["evidence"],
                        "human_supported": None,
                    }
                )
                + "\n"
            )
            key_row: dict = {"item_id": e["item_id"], "judge_supported": e["supported"]}
            if judge_meta is not None:
                key_row["judge"] = judge_meta
            kf.write(json.dumps(key_row) + "\n")
    return to_label_path, key_path


def compute_judge_agreement(labels_path: Path, key_path: Path, *, seed: int = 0) -> dict:
    """Compute Cohen's kappa, bootstrap CI, confusion matrix, and PASS/FAIL."""
    label_rows = read_jsonl(labels_path)
    key_rows = read_jsonl(key_path)
    judge_meta = assert_single_judge(key_rows)
    if judge_meta is None:
        meta_path = key_path.with_suffix(".meta.json")
        if meta_path.exists():
            judge_meta = json.loads(meta_path.read_text(encoding="utf-8")).get("judge")
    key_map: dict[str, bool] = {}
    for r in key_rows:
        coerced_key = coerce_bool(r.get("judge_supported"))
        if coerced_key is None:
            raise ValueError(
                f"Invalid judge_supported value for {r.get('item_id')}: "
                f"{r.get('judge_supported')!r}"
            )
        key_map[r["item_id"]] = coerced_key

    y_human: list[bool] = []
    y_judge: list[bool] = []
    for r in label_rows:
        raw_h = r.get("human_supported")
        if raw_h is None:
            raise ValueError(
                f"Unlabelled item {r.get('item_id')}: human_supported is null. "
                "Complete all labels before running judge-agreement."
            )
        coerced_h = coerce_bool(raw_h)
        if coerced_h is None:
            raise ValueError(
                f"Invalid human_supported value for {r.get('item_id')}: {raw_h!r}"
            )
        iid = r["item_id"]
        if iid not in key_map:
            raise ValueError(f"Item {iid} missing from key file {key_path}")
        y_human.append(coerced_h)
        y_judge.append(key_map[iid])

    kappa = cohens_kappa(y_human, y_judge)
    # Bootstrap CI over paired (human, judge) items
    rng = random.Random(seed)
    boot_kappas: list[float] = []
    n = len(y_human)
    if n > 0:
        indices = list(range(n))
        for _ in range(2000):
            sample_idx = rng.choices(indices, k=n)
            k_val = cohens_kappa(
                [y_human[i] for i in sample_idx],
                [y_judge[i] for i in sample_idx],
            )
            if k_val is not None:
                boot_kappas.append(k_val)
    boot_kappas.sort()
    ci = (
        {
            "lo": round(boot_kappas[int(0.025 * len(boot_kappas))], 4),
            "hi": round(boot_kappas[int(0.975 * len(boot_kappas))], 4),
        }
        if boot_kappas
        else {"lo": None, "hi": None}
    )

    tp = sum(1 for h, j in zip(y_human, y_judge, strict=True) if h and j)
    fp = sum(1 for h, j in zip(y_human, y_judge, strict=True) if not h and j)
    fn = sum(1 for h, j in zip(y_human, y_judge, strict=True) if h and not j)
    tn = sum(1 for h, j in zip(y_human, y_judge, strict=True) if not h and not j)

    status = "PASS" if (kappa is not None and kappa >= 0.6) else "FAIL"
    return {
        "mode": "judge-agreement",
        "judge": judge_meta,
        "n": n,
        "kappa": kappa,
        "ci": ci,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "status": status,
    }


def _resolve_run_dir(run_arg: str | None, resume_arg: str | None) -> tuple[str, Path]:
    run_id = resume_arg or run_arg or datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    return run_id, Path("evals/runs") / run_id


def _record_judge_history(manifest: dict, judge_meta: dict) -> dict:
    """Update manifest['judge'] to the active judge and append to judge_history."""
    history = list(manifest.get("judge_history") or [])
    if not history and isinstance(manifest.get("judge"), dict):
        history.append(
            {
                "timestamp_utc": manifest.get("timestamp_utc", datetime.now(UTC).isoformat()),
                **manifest["judge"],
            }
        )
    last = history[-1] if history else None
    same_as_last = (
        last is not None
        and last.get("model") == judge_meta.get("model")
        and last.get("family") == judge_meta.get("family")
        and last.get("same_family_judge") == judge_meta.get("same_family_judge")
    )
    if not same_as_last:
        history.append({"timestamp_utc": datetime.now(UTC).isoformat(), **judge_meta})
    manifest["judge"] = judge_meta
    manifest["judge_history"] = history
    return manifest


async def prepare_run_manifest(
    *,
    run_dir: Path,
    golden_path: str,
    arms_snap: dict[str, dict],
    judge_meta: dict,
    is_resume: bool,
    force_resume: bool = False,
    interleaved: bool | None = None,
    sample_ids: list[str] | None = None,
    include_corpus: bool = True,
) -> dict:
    """Create or validate manifest.json; block resume on drift unless --force-resume."""
    manifest_path = run_dir / "manifest.json"
    current = await build_manifest(
        golden_path=golden_path,
        arms=arms_snap,
        judge_meta=judge_meta,
        include_corpus=include_corpus,
        interleaved=interleaved,
        sample_ids=sample_ids,
    )
    if manifest_path.exists():
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
        if is_resume:
            drifts = check_manifest_drift(stored, current)
            if drifts:
                diff_text = "\n  - ".join(drifts)
                if not force_resume:
                    raise SystemExit(
                        f"Manifest drift detected on --resume (pass --force-resume to override):\n"
                        f"  - {diff_text}"
                    )
                overrides = list(stored.get("resume_overrides") or [])
                overrides.append(
                    {"timestamp": datetime.now(UTC).isoformat(), "diff": drifts}
                )
                stored["resume_overrides"] = overrides
        _record_judge_history(stored, judge_meta)
        manifest_path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
        return stored

    current["judge_history"] = [
        {"timestamp_utc": current["timestamp_utc"], **judge_meta}
    ]
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


async def main() -> None:
    parser = argparse.ArgumentParser(description="OmniAgent evaluation runner")
    parser.add_argument(
        "--mode",
        choices=[
            "ablation",
            "triad",
            "reflection",
            "abstention-curve",
            "export-labels",
            "judge-agreement",
            "ragas",
        ],
        default="ablation",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0, help="Stratified sample size")
    parser.add_argument("--run", default=None, help="Existing run_id to reuse/score")
    parser.add_argument("--resume", default=None, help="Run ID to resume generation/judging")
    parser.add_argument(
        "--force-resume",
        action="store_true",
        help="Allow --resume even if golden/corpus/settings drifted",
    )
    parser.add_argument("--max-item-retries", type=int, default=2)
    parser.add_argument("--n", type=int, default=100, help="Sample size for export-labels")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--labels", default=None, help="Labelled JSONL for judge-agreement")
    parser.add_argument("--key", default=None, help="Key JSONL for judge-agreement")
    args = parser.parse_args()

    s = get_settings()

    if args.mode == "export-labels":
        if not args.run:
            raise SystemExit("--run <run_id> is required for export-labels")
        to_label, key_path = export_labels_for_run(args.run, n=args.n, seed=args.seed)
        print(f"to_label: {to_label}\nkey: {key_path}")
        return

    if args.mode == "judge-agreement":
        if not args.labels:
            raise SystemExit("--labels <file> is required for judge-agreement")
        labels_path = Path(args.labels)
        if args.key:
            key_path = Path(args.key)
        else:
            run_id = labels_path.stem.removeprefix("to_label_")
            key_path = labels_path.parent / f"key_{run_id}.jsonl"
        payload = compute_judge_agreement(labels_path, key_path, seed=args.seed)
        json_path, _ = write_reports("judge-agreement", payload)
        print(f"report: {json_path}")
        print(json.dumps(payload, indent=2))
        return

    golden = load_golden(s.eval_golden_path)
    sample_ids: list[str] | None = None
    if args.sample:
        golden = stratified_sample(golden, args.sample, seed=args.seed)
        sample_ids = [item.get("id") or item["query"] for item in golden]
    elif args.limit:
        golden = golden[: args.limit]
        sample_ids = [item.get("id") or item["query"] for item in golden]

    if args.mode == "ablation":
        manifest = await build_manifest(golden_path=s.eval_golden_path, sample_ids=sample_ids)
        ab = await run_ablation(golden)
        payload = {
            "mode": "ablation",
            "golden_items": len(golden),
            "manifest": manifest,
            **ab,
        }
        json_path, _ = write_reports("ablation", payload)
        print(f"report: {json_path}")
        print(json.dumps(payload["arms"], indent=2))
        await get_engine().dispose()
        return

    if args.mode == "abstention-curve":
        manifest = await build_manifest(golden_path=s.eval_golden_path, sample_ids=sample_ids)
        curve_data = await run_abstention_curve(golden)
        payload = {"mode": "abstention-curve", "manifest": manifest, **curve_data}
        json_path, _ = write_reports("abstention-curve", payload)
        print(f"report: {json_path}")
        print(
            json.dumps(
                {
                    "auroc": payload["auroc"],
                    "recommended_threshold": payload["recommended_threshold"],
                },
                indent=2,
            )
        )
        await get_engine().dispose()
        return

    if args.mode == "ragas":
        if not args.run:
            raise SystemExit("--run <run_id> is required for ragas")
        from app.eval.ragas_adapter import run_ragas_mode

        payload = await run_ragas_mode(args.run)
        json_path, _ = write_reports("ragas", payload)
        print(f"report: {json_path}")
        print(json.dumps(payload.get("aggregate"), indent=2))
        return

    # Triad or Reflection (generation + independent judging)
    from langgraph.checkpoint.memory import MemorySaver

    run_id, run_dir = _resolve_run_dir(args.run, args.resume)
    judge_llm, judge_meta = build_judge_client()
    arms_snap = (
        {
            "reflection_off": full_settings_snapshot(s, max_reflections=0),
            "reflection_on": full_settings_snapshot(s, max_reflections=s.max_reflections),
        }
        if args.mode == "reflection"
        else {"default": full_settings_snapshot(s)}
    )
    manifest = await prepare_run_manifest(
        run_dir=run_dir,
        golden_path=s.eval_golden_path,
        arms_snap=arms_snap,
        judge_meta=judge_meta,
        is_resume=bool(args.resume),
        force_resume=args.force_resume,
        interleaved=(True if args.mode == "reflection" else None),
        sample_ids=sample_ids,
    )
    if manifest.get("sample_ids"):
        id_set = set(manifest["sample_ids"])
        golden = [
            x
            for x in load_golden(s.eval_golden_path)
            if (x.get("id") or x["query"]) in id_set
        ]

    gen_llm = LLMClient()
    retriever = RetrievalPipeline()

    if args.mode == "triad":
        if not args.run:
            graph = build_graph(
                gen_llm, retriever, checkpointer=MemorySaver(), max_reflections=s.max_reflections
            )
            await generate_arm(
                "default",
                golden,
                graph=graph,
                run_dir=run_dir,
                max_item_retries=args.max_item_retries,
            )
        judged = await judge_arm("default", run_dir, judge_llm, judge_meta=judge_meta)
        agg = aggregate_triad(judged)
        payload = {
            "mode": "triad",
            "run_id": run_id,
            "golden_items": len(golden),
            "manifest": manifest,
            "aggregate": agg,
            "per_item": judged,
        }
        json_path, _ = write_reports("triad", payload)
        print(f"report: {json_path}")
        print(json.dumps(agg, indent=2))
    else:
        # reflection (interleaved per item)
        if not args.run:
            off_graph = build_graph(
                gen_llm, retriever, checkpointer=MemorySaver(), max_reflections=0
            )
            on_graph = build_graph(
                gen_llm,
                retriever,
                checkpointer=MemorySaver(),
                max_reflections=s.max_reflections,
            )
            await generate_paired_arms(
                [("reflection_off", off_graph), ("reflection_on", on_graph)],
                golden,
                run_dir=run_dir,
                max_item_retries=args.max_item_retries,
            )
        judged_off = await judge_arm(
            "reflection_off", run_dir, judge_llm, judge_meta=judge_meta
        )
        judged_on = await judge_arm(
            "reflection_on", run_dir, judge_llm, judge_meta=judge_meta
        )
        agg_off = aggregate_triad(judged_off)
        agg_on = aggregate_triad(judged_on)
        paired = paired_reflection_summary(judged_off, judged_on)
        payload = {
            "mode": "reflection",
            "run_id": run_id,
            "golden_items": len(golden),
            "manifest": manifest,
            "max_reflections_off": 0,
            "max_reflections_on": s.max_reflections,
            "avg_reflections_on": avg_reflections(judged_on),
            "paired": paired,
            "aggregate_reflection_off": agg_off,
            "aggregate_reflection_on": agg_on,
            "delta": reflection_delta(agg_off, agg_on),
            "per_item_reflection_off": judged_off,
            "per_item_reflection_on": judged_on,
        }
        json_path, _ = write_reports("reflection", payload)
        print(f"report: {json_path}")
        print(json.dumps(paired["metrics"]["groundedness_judge"], indent=2))

    await get_engine().dispose()


if __name__ == "__main__":
    configure_logging()
    asyncio.run(main())
