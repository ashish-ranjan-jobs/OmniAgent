"""Report aggregation and JSON/Markdown writers (pure functions)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from app.eval.stats import paired_bootstrap_ci, wilson_interval


def _fmt(v: object) -> str:
    return "n/a" if v is None else str(v)


def _grounded_val(item: dict) -> float | None:
    if "groundedness_judge" in item and item["groundedness_judge"] is not None:
        return float(item["groundedness_judge"])
    return None


def normalize_legacy_v1_rows(rows: list[dict]) -> list[dict]:
    """Map v1 self-graded `groundedness` field to `groundedness_self` (never judge)."""
    out: list[dict] = []
    for row in rows:
        copy = dict(row)
        if "groundedness" in copy and "groundedness_self" not in copy:
            copy["groundedness_self"] = copy.pop("groundedness")
        out.append(copy)
    return out


def assert_single_judge(rows: list[dict]) -> dict | None:
    """Refuse to aggregate or export rows scored by different judges.

    Returns the shared judge metadata dict if present, else None.
    """
    judges: dict[tuple[str | None, str | None], dict] = {}
    for row in rows:
        j = row.get("judge")
        if isinstance(j, dict) and j.get("model"):
            key = (j.get("model"), j.get("family"))
            judges[key] = j
    if len(judges) > 1:
        formatted = ", ".join(f"{m} ({f})" for m, f in sorted(judges))
        raise ValueError(f"Cannot combine rows scored by mixed judges: {formatted}")
    return next(iter(judges.values()), None)


def aggregate_triad(per_item: list[dict]) -> dict:
    """Aggregate per-item triad scores (pure function: no I/O, testable)."""
    assert_single_judge(per_item)
    g_vals = [v for x in per_item if (v := _grounded_val(x)) is not None]
    g_self_vals = [
        float(x["groundedness_self"])
        for x in per_item
        if x.get("groundedness_self") is not None
    ]
    ctx_vals = [
        float(x["context_relevance"])
        for x in per_item
        if x.get("context_relevance") is not None
    ]
    ans_vals = [
        float(x["answer_relevance"])
        for x in per_item
        if x.get("answer_relevance") is not None
    ]
    refusals = [x for x in per_item if "correct_refusal" in x]
    answerable_valid = [
        x
        for x in per_item
        if not x.get("unanswerable") and not x.get("error") and "correct_refusal" not in x
    ]
    false_refusals = sum(1 for x in answerable_valid if x.get("false_refusal") or x.get("refused"))
    errors = [x for x in per_item if x.get("error")]

    mean_g = round(sum(g_vals) / len(g_vals), 3) if g_vals else None
    return {
        "context_relevance": round(sum(ctx_vals) / len(ctx_vals), 3) if ctx_vals else None,
        "groundedness": mean_g,
        "groundedness_judge": mean_g,
        "groundedness_self": (
            round(sum(g_self_vals) / len(g_self_vals), 3) if g_self_vals else None
        ),
        "answer_relevance": round(sum(ans_vals) / len(ans_vals), 3) if ans_vals else None,
        "hallucination_rate": round(1 - mean_g, 3) if mean_g is not None else None,
        "refusal_accuracy": (
            round(sum(1 for x in refusals if x["correct_refusal"]) / len(refusals), 3)
            if refusals
            else None
        ),
        "answer_rate": (
            round((len(answerable_valid) - false_refusals) / len(answerable_valid), 3)
            if answerable_valid
            else None
        ),
        "false_refusals": false_refusals,
        "n_scored": len(g_vals),
        "n_unanswerable": len(refusals),
        "n_errors": len(errors),
    }


def reflection_delta(off: dict, on: dict) -> dict:
    """Delta between the reflection-off and reflection-on aggregates (pure)."""
    h_off, h_on = off["hallucination_rate"], on["hallucination_rate"]
    reduction_abs = round(h_off - h_on, 3) if (h_off is not None and h_on is not None) else None
    reduction_pct = (
        round((h_off - h_on) / h_off * 100, 1)
        if (h_off is not None and h_on is not None and h_off > 0)
        else None
    )
    refusal_delta = None
    if off["refusal_accuracy"] is not None and on["refusal_accuracy"] is not None:
        refusal_delta = round(on["refusal_accuracy"] - off["refusal_accuracy"], 3)

    def d(key: str) -> float | None:
        if off.get(key) is None or on.get(key) is None:
            return None
        return round(on[key] - off[key], 3)

    return {
        "groundedness": {
            "off": off["groundedness"],
            "on": on["groundedness"],
            "delta": d("groundedness"),
        },
        "hallucination_rate": {
            "off": h_off,
            "on": h_on,
            "reduction_absolute": reduction_abs,
            "reduction_percent": reduction_pct,
        },
        "answer_relevance_delta": d("answer_relevance"),
        "context_relevance_delta": d("context_relevance"),
        "refusal_accuracy_delta": refusal_delta,
        "n_scored": on["n_scored"],
        "n_unanswerable": on["n_unanswerable"],
    }


def avg_reflections(per_item: list[dict]) -> float:
    """Mean reflection count over scored items (pure)."""
    vals = [
        x.get("reflection_count", x.get("reflections", 0))
        for x in per_item
        if ("reflection_count" in x or "reflections" in x) and not x.get("error")
    ]
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def _item_key(row: dict) -> str:
    return str(row.get("id") or row.get("query"))


def _metric_value(row: dict, metric: str) -> float | None:
    if row.get("error"):
        return None
    if metric == "groundedness_judge":
        return _grounded_val(row)
    val = row.get(metric)
    return float(val) if val is not None else None


def _exclusion_reason(row: dict | None, metric: str) -> str:
    if row is None:
        return "missing_in_arm"
    if row.get("error"):
        return "generation_error"
    if row.get("unanswerable"):
        return "unanswerable"
    if row.get("false_refusal") or row.get("refused"):
        return "false_refusal"
    if (row.get("judge_errors") or {}).get(metric):
        return "judge_error"
    return "missing_metric"


def _ci_conclusion(ci: dict) -> str:
    if ci["n"] == 0 or ci["lo"] is None or ci["hi"] is None:
        return "no paired items"
    if ci["lo"] > 0 or ci["hi"] < 0:
        return "95% CI excludes 0 -> measurable difference"
    return f"95% CI includes 0 -> no measurable difference at n_paired = {ci['n']}"


def paired_reflection_summary(
    off_rows: list[dict],
    on_rows: list[dict],
    *,
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict:
    """Compute paired bootstrap CIs, win/tie/loss, exclusions, and Wilson intervals."""
    assert_single_judge([*off_rows, *on_rows])
    off_map = {_item_key(r): r for r in off_rows}
    on_map = {_item_key(r): r for r in on_rows}
    all_keys = list(dict.fromkeys([*off_map.keys(), *on_map.keys()]))

    metrics_out: dict[str, dict] = {}
    paired_metrics = (
        "groundedness_judge",
        "answer_relevance",
        "context_relevance",
        "groundedness_self",
    )
    for metric in paired_metrics:
        off_vals: list[float] = []
        on_vals: list[float] = []
        diffs: list[float] = []
        exclusions: dict[str, int] = {}
        for k in all_keys:
            r_off = off_map.get(k)
            r_on = on_map.get(k)
            v_off = _metric_value(r_off, metric) if r_off else None
            v_on = _metric_value(r_on, metric) if r_on else None
            if v_off is not None and v_on is not None:
                off_vals.append(v_off)
                on_vals.append(v_on)
                diffs.append(v_on - v_off)
            else:
                reason = (
                    _exclusion_reason(r_off, metric)
                    if v_off is None
                    else _exclusion_reason(r_on, metric)
                )
                if reason != "unanswerable":
                    exclusions[reason] = exclusions.get(reason, 0) + 1

        ci = paired_bootstrap_ci(diffs, n_resamples=n_resamples, seed=seed)
        wins = sum(1 for d in diffs if d > 0)
        ties = sum(1 for d in diffs if d == 0)
        losses = sum(1 for d in diffs if d < 0)
        metrics_out[metric] = {
            "n_paired": len(diffs),
            "exclusions": exclusions,
            "mean_off": round(sum(off_vals) / len(off_vals), 4) if off_vals else None,
            "mean_on": round(sum(on_vals) / len(on_vals), 4) if on_vals else None,
            "ci": ci,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "conclusion": _ci_conclusion(ci),
        }

    def _rates(rows: list[dict]) -> dict:
        unans = [r for r in rows if "correct_refusal" in r and not r.get("error")]
        ans = [
            r
            for r in rows
            if not r.get("unanswerable") and not r.get("error") and "correct_refusal" not in r
        ]
        k_ref = sum(1 for r in unans if r.get("correct_refusal"))
        k_ans = sum(1 for r in ans if not (r.get("false_refusal") or r.get("refused")))
        return {
            "refusal_accuracy": wilson_interval(k_ref, len(unans)),
            "answer_rate": wilson_interval(k_ans, len(ans)),
        }

    return {
        "metrics": metrics_out,
        "rates_off": _rates(off_rows),
        "rates_on": _rates(on_rows),
    }


def _triad_md(a: dict) -> list[str]:
    return [
        f"- context relevance: {_fmt(a.get('context_relevance'))}",
        f"- groundedness (judge): {_fmt(a.get('groundedness_judge', a.get('groundedness')))}",
        f"- groundedness (self): {_fmt(a.get('groundedness_self'))}",
        f"- answer relevance: {_fmt(a.get('answer_relevance'))}",
        f"- hallucination rate (1 - groundedness): {_fmt(a.get('hallucination_rate'))}",
        f"- refusal accuracy (unanswerable): {_fmt(a.get('refusal_accuracy'))}",
        f"- answer rate (answerable): {_fmt(a.get('answer_rate'))}",
        f"- n scored: {a['n_scored']}, n unanswerable: {a['n_unanswerable']}, "
        f"n errors: {a['n_errors']}",
    ]


def _manifest_md(manifest: dict | None) -> list[str]:
    if not manifest:
        return []
    judge = manifest.get("judge") or {}
    gen = manifest.get("generator") or {}
    host = manifest.get("host") or {}
    git = manifest.get("git") or {}
    lines: list[str] = []
    if judge.get("same_family_judge") is True:
        lines += [
            "> **WARNING (`same_family_judge: true`)**: judge and generator share the same "
            "model family or model; groundedness scores may reflect self-preference bias.",
            "",
        ]
    elif judge.get("same_family_judge") is None:
        lines += [
            "> **WARNING (`same_family_judge: null`)**: judge family undeclared "
            "(`EVAL_JUDGE_FAMILY` is empty); judge independence is unverified.",
            "",
        ]
    lines += [
        "## Run manifest",
        f"- git: `{git.get('sha', 'unknown')}` (dirty={git.get('dirty', False)})",
        f"- timestamp_utc: {manifest.get('timestamp_utc', 'n/a')}",
        f"- host: {host.get('platform', 'n/a')} | CPU: {host.get('cpu_model', 'n/a')} "
        f"({host.get('cpu_count', 'n/a')} cores) | RAM: {host.get('ram_gb', 'n/a')} GB",
        f"- generator: strong=`{gen.get('strong_model')}`, fast=`{gen.get('fast_model')}` "
        f"(family={gen.get('family')})",
        f"- judge: `{judge.get('model')}` (family={judge.get('family')}, "
        f"same_family_judge={judge.get('same_family_judge')})",
        "",
    ]
    return lines


def write_reports(
    mode: str, payload: dict, out_dir: str = "evals/results"
) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    json_path = out / f"{mode}_{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path = out / f"{mode}_{stamp}.md"
    lines = [f"# OmniAgent eval: {mode}", ""]
    lines += _manifest_md(payload.get("manifest"))

    if mode == "ablation":
        lines += [
            "| arm | recall@5 | mrr | p50_latency_ms | p95_latency_ms | n |",
            "|---|---|---|---|---|---|",
        ]
        for arm, m in payload["arms"].items():
            lines.append(
                f"| {arm} | {m['recall@5']} | {m['mrr']} | {m['p50_latency_ms']} | "
                f"{m.get('p95_latency_ms', 'n/a')} | {m['n']} |"
            )
        if payload.get("by_category"):
            lines += ["", "## Breakdown by category", ""]
            lines += ["| arm | category | recall@5 | mrr | n |", "|---|---|---|---|---|"]
            for arm, cats in payload["by_category"].items():
                for cat, m in cats.items():
                    lines.append(
                        f"| {arm} | {cat} | {m['recall@5']} | {m['mrr']} | {m['n']} |"
                    )
    elif mode == "reflection":
        lines += [
            f"- arms: MAX_REFLECTIONS={payload['max_reflections_off']} (off) "
            f"vs {payload['max_reflections_on']} (on)",
            f"- avg reflections (on arm): {payload['avg_reflections_on']}",
            "",
        ]
        if "paired" in payload:
            lines += ["## Paired comparison (primary)", ""]
            for mname, mdata in payload["paired"]["metrics"].items():
                ci = mdata["ci"]
                lines.append(
                    f"- **{mname}**: n_paired={mdata['n_paired']}, "
                    f"OFF={_fmt(mdata['mean_off'])}, ON={_fmt(mdata['mean_on'])}, "
                    f"diff={_fmt(ci['mean'])} 95% CI [{_fmt(ci['lo'])}, {_fmt(ci['hi'])}], "
                    f"W/T/L={mdata['wins']}/{mdata['ties']}/{mdata['losses']}, "
                    f"exclusions={mdata['exclusions']} — **{mdata['conclusion']}**"
                )
            lines += [
                "",
                "### Rates (Wilson 95% CI)",
                f"- OFF refusal_accuracy: {payload['paired']['rates_off']['refusal_accuracy']}",
                f"- ON refusal_accuracy: {payload['paired']['rates_on']['refusal_accuracy']}",
                f"- OFF answer_rate: {payload['paired']['rates_off']['answer_rate']}",
                f"- ON answer_rate: {payload['paired']['rates_on']['answer_rate']}",
                "",
                "## unpaired — not for inference",
                "",
            ]
        d = payload["delta"]
        lines += [
            "## Reflection off",
            *_triad_md(payload["aggregate_reflection_off"]),
            "",
            "## Reflection on",
            *_triad_md(payload["aggregate_reflection_on"]),
            "",
            "## Delta (on - off)",
            f"- groundedness: {_fmt(d['groundedness']['off'])} -> {_fmt(d['groundedness']['on'])} "
            f"(delta {_fmt(d['groundedness']['delta'])})",
            f"- hallucination rate: {_fmt(d['hallucination_rate']['off'])} -> "
            f"{_fmt(d['hallucination_rate']['on'])} "
            f"(absolute reduction {_fmt(d['hallucination_rate']['reduction_absolute'])}, "
            f"relative {_fmt(d['hallucination_rate']['reduction_percent'])}%)",
            f"- answer relevance delta: {_fmt(d['answer_relevance_delta'])}",
            f"- context relevance delta: {_fmt(d['context_relevance_delta'])}",
            f"- refusal accuracy delta: {_fmt(d['refusal_accuracy_delta'])}",
            f"- n scored: {d['n_scored']}, n unanswerable: {d['n_unanswerable']}",
        ]
    elif mode == "abstention-curve":
        lines += [
            f"- signal: {payload.get('confidence_signal')}",
            f"- AUROC: {_fmt(payload.get('auroc'))}",
            f"- recommended threshold (refusal_accuracy >= 0.8): "
            f"{_fmt(payload.get('recommended_threshold'))}",
            "",
            "| threshold | answer_rate | refusal_accuracy |",
            "|---|---|---|",
        ]
        for row in payload.get("curve", []):
            lines.append(
                f"| {row['threshold']} | {row['answer_rate']} | {row['refusal_accuracy']} |"
            )
    elif mode == "judge-agreement":
        ci = payload.get("ci") or {}
        cm = payload.get("confusion_matrix") or {}
        judge = payload.get("judge") or (payload.get("manifest") or {}).get("judge")
        if isinstance(judge, dict) and judge.get("model"):
            if judge.get("same_family_judge") is True:
                lines += [
                    "> **WARNING (`same_family_judge: true`)**: judge and generator share the same "
                    "model family or model.",
                    "",
                ]
            elif judge.get("same_family_judge") is None:
                lines += [
                    "> **WARNING (`same_family_judge: null`)**: judge family undeclared.",
                    "",
                ]
            lines.append(
                f"- judge: `{judge.get('model')}` (family={judge.get('family')}, "
                f"same_family_judge={judge.get('same_family_judge')})"
            )
        else:
            lines.append("- judge: unknown")
        lines += [
            f"- n: {payload.get('n')}",
            f"- Cohen's kappa: {_fmt(payload.get('kappa'))} "
            f"(95% CI [{_fmt(ci.get('lo'))}, {_fmt(ci.get('hi'))}])",
            f"- status: **{payload.get('status')}** (threshold >= 0.6)",
            f"- confusion_matrix: TP={cm.get('tp', 0)}, FP={cm.get('fp', 0)}, "
            f"FN={cm.get('fn', 0)}, TN={cm.get('tn', 0)}",
        ]
    elif mode == "ragas":
        agg = payload.get("aggregate") or {}
        lines += [
            f"- faithfulness: {_fmt(agg.get('faithfulness'))}",
            f"- context_precision: {_fmt(agg.get('context_precision'))}",
            f"- n: {agg.get('n', 0)}",
        ]
        if payload.get("paired"):
            lines += ["", "## Paired comparison", ""]
            for mname, mdata in payload["paired"].items():
                ci = mdata["ci"]
                lines.append(
                    f"- **{mname}**: n_paired={mdata['n_paired']}, "
                    f"diff={_fmt(ci['mean'])} 95% CI [{_fmt(ci['lo'])}, {_fmt(ci['hi'])}]"
                )
    else:
        lines += _triad_md(payload["aggregate"])

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
