"""Render README.md benchmark block from evals/results/CANONICAL.json.

Usage:
  python scripts/render_benchmarks.py          # update README.md in place
  python scripts/render_benchmarks.py --check  # exit non-zero if README.md is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.eval.report import normalize_legacy_v1_rows, paired_reflection_summary

START_MARKER = "<!-- BENCHMARKS:START -->"
END_MARKER = "<!-- BENCHMARKS:END -->"


def _manifest_summary(data: dict) -> str:
    m = data.get("manifest") or {}
    if not m:
        return "manifest: not recorded (legacy v1)"
    host = (m.get("host") or {}).get("cpu_model") or "unknown host"
    gen = (m.get("generator") or {}).get("strong_model") or "n/a"
    judge = m.get("judge") or {}
    j_model = judge.get("model") or "n/a"
    same = judge.get("same_family_judge")
    n = data.get("golden_items") or data.get("n_answerable") or "n/a"
    return f"host=`{host}`, generator=`{gen}`, judge=`{j_model}` (same_family={same}), n={n}"


def render_block(canonical_path: Path, root: Path = Path(".")) -> str:
    cfg = json.loads(canonical_path.read_text(encoding="utf-8"))
    lines: list[str] = [START_MARKER, ""]

    lines.append("### Phase 1 (v2 corpus, 48 docs, 254 golden queries)")
    lines.append("")

    for key, title in (
        ("ablation", "Retrieval ablation"),
        ("abstention-curve", "Abstention curve"),
        ("reflection", "Paired reflection delta"),
        ("ragas", "RAGAS"),
    ):
        rel = cfg.get(key)
        if not rel:
            lines.append(f"- **{title}**: not yet measured (no Postgres/Ollama in CI/sandbox).")
            continue
        report_path = root / rel
        data = json.loads(report_path.read_text(encoding="utf-8"))
        lines.append(f"- **{title}** (`{rel}` — {_manifest_summary(data)}):")
        if key == "ablation":
            lines.append("")
            lines.append("| arm | recall@5 | MRR | p50 ms | p95 ms | n |")
            lines.append("|---|---|---|---|---|---|")
            for arm, m in data["arms"].items():
                lines.append(
                    f"| {arm} | {m['recall@5']} | {m['mrr']} | {m['p50_latency_ms']} | "
                    f"{m.get('p95_latency_ms', 'n/a')} | {m['n']} |"
                )
            lines.append("")
        elif key == "abstention-curve":
            lines.append(
                f"  AUROC={data.get('auroc')}, "
                f"recommended_threshold={data.get('recommended_threshold')}"
            )
        elif key == "reflection":
            g = (data.get("paired") or {}).get("metrics", {}).get("groundedness_judge") or {}
            ci = g.get("ci") or {}
            lines.append(
                f"  groundedness_judge n_paired={g.get('n_paired')}, "
                f"diff={ci.get('mean')} 95% CI [{ci.get('lo')}, {ci.get('hi')}] "
                f"({g.get('conclusion')})"
            )
        elif key == "ragas":
            agg = data.get("aggregate") or {}
            lines.append(
                f"  faithfulness={agg.get('faithfulness')}, "
                f"context_precision={agg.get('context_precision')}, n={agg.get('n')}"
            )

    lines.append("")
    lines.append("### v1 (unpaired, self-judged)")
    lines.append("")
    v1_ab = cfg.get("v1_ablation")
    if v1_ab and (root / v1_ab).exists():
        ab = json.loads((root / v1_ab).read_text(encoding="utf-8"))
        lines.append(f"Retrieval ablation (`{v1_ab}`, 24-doc corpus, top-8, n=12):")
        lines.append("")
        lines.append("| arm | recall@5 | MRR | p50 latency |")
        lines.append("|---|---|---|---|")
        for arm, m in ab["arms"].items():
            lines.append(f"| {arm} | {m['recall@5']} | {m['mrr']} | {m['p50_latency_ms']} ms |")
        lines.append("")
    v1_ab_top3 = cfg.get("v1_ablation_top3")
    if v1_ab_top3 and (root / v1_ab_top3).exists():
        ab3 = json.loads((root / v1_ab_top3).read_text(encoding="utf-8"))
        rerank_p50 = ab3["arms"]["dense+bm25+rerank"]["p50_latency_ms"]
        lines.append(
            f"Tight-budget top-3 ablation (`{v1_ab_top3}`, n=12): "
            f"dense+bm25+rerank p50 {rerank_p50} ms."
        )
        lines.append("")

    v1_ref = cfg.get("v1_reflection")
    if v1_ref and (root / v1_ref).exists():
        ref = json.loads((root / v1_ref).read_text(encoding="utf-8"))
        paired = paired_reflection_summary(
            normalize_legacy_v1_rows(ref["per_item_reflection_off"]),
            normalize_legacy_v1_rows(ref["per_item_reflection_on"]),
        )
        g_self = paired["metrics"]["groundedness_self"]
        ci = g_self["ci"]
        sign = "+" if (ci["mean"] or 0) >= 0 else ""
        lo_sign = "+" if (ci["lo"] or 0) >= 0 else ""
        hi_sign = "+" if (ci["hi"] or 0) >= 0 else ""
        conclusion_short = (
            "measurable difference"
            if "excludes 0" in g_self["conclusion"]
            else "no measurable difference"
        )
        lines.append(
            f"Reflection v1 paired re-analysis (`{v1_ref}`, self-judged): "
            f"n_paired={g_self['n_paired']}, mean diff {sign}{ci['mean']:.3f}, "
            f"95% CI [{lo_sign}{ci['lo']:.3f}, {hi_sign}{ci['hi']:.3f}], "
            f"self-judged, {conclusion_short}; "
            f"refusal accuracy {ref['aggregate_reflection_on']['refusal_accuracy']}."
        )
        d = ref["delta"]
        lines.append("")
        lines.append(
            f"unpaired — not for inference: groundedness {d['groundedness']['off']} -> "
            f"{d['groundedness']['on']} (delta {d['groundedness']['delta']})."
        )

    lines.extend(["", END_MARKER])
    return "\n".join(lines)


def update_readme(readme_path: Path, block: str, *, check: bool = False) -> bool:
    text = readme_path.read_text(encoding="utf-8")
    start = text.find(START_MARKER)
    end = text.find(END_MARKER)
    if start == -1 or end == -1 or end < start:
        raise ValueError("README.md is missing <!-- BENCHMARKS:START --> / <!-- BENCHMARKS:END -->")
    new_text = text[:start] + block + text[end + len(END_MARKER) :]
    if check:
        return new_text == text
    readme_path.write_text(new_text, encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Render README benchmark block")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if README is stale")
    parser.add_argument("--canonical", default="evals/results/CANONICAL.json")
    parser.add_argument("--readme", default="README.md")
    args = parser.parse_args()

    block = render_block(Path(args.canonical))
    ok = update_readme(Path(args.readme), block, check=args.check)
    if args.check and not ok:
        print("README.md benchmark block is out of date. Run: python scripts/render_benchmarks.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
