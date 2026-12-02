"""Optional RAGAS >= 0.2 adapter (lazy-imported so core install stays lean)."""

from __future__ import annotations

import json
from pathlib import Path

from app.core.config import Settings, get_settings
from app.eval.generate import latest_by_id, read_jsonl
from app.eval.stats import paired_bootstrap_ci
from app.llm.client import build_judge_client


def build_samples(run_rows: list[dict]) -> list[dict]:
    """Pure converter: run rows -> RAGAS sample dicts (no ragas import).

    Includes only answerable items that were not refused and had no error.
    """
    samples: list[dict] = []
    for row in run_rows:
        if row.get("error") or row.get("unanswerable") or row.get("refused"):
            continue
        samples.append(
            {
                "id": row.get("id") or row.get("query"),
                "user_input": row["query"],
                "retrieved_contexts": [
                    str(ev.get("content") or "") for ev in (row.get("evidence") or [])
                ],
                "response": row.get("answer") or "",
            }
        )
    return samples


def score(samples: list[dict], judge_settings: Settings | None = None) -> list[dict]:
    """Score samples with RAGAS Faithfulness & LLMContextPrecisionWithoutReference."""
    if not samples:
        return []
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference

    s = judge_settings or get_settings()
    base_url = s.eval_judge_base_url or s.llm_base_url
    model = s.eval_judge_model or s.llm_model
    api_key = s.eval_judge_api_key or s.llm_api_key or "ollama"
    timeout_s = s.eval_judge_timeout_s or s.llm_timeout_s

    chat = ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=0.0,
        timeout=timeout_s,
    )
    evaluator_llm = LangchainLLMWrapper(chat)
    ragas_samples = [
        SingleTurnSample(
            user_input=item["user_input"],
            retrieved_contexts=item["retrieved_contexts"],
            response=item["response"],
        )
        for item in samples
    ]
    dataset = EvaluationDataset(samples=ragas_samples)
    res = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), LLMContextPrecisionWithoutReference()],
        llm=evaluator_llm,
    )
    df = res.to_pandas()
    out: list[dict] = []
    for item, (_, row) in zip(samples, df.iterrows(), strict=True):
        f_val = row.get("faithfulness")
        cp_val = row.get("llm_context_precision_without_reference")
        out.append(
            {
                "id": item["id"],
                "user_input": item["user_input"],
                "faithfulness": None if f_val != f_val else round(float(f_val), 4),
                "context_precision": None if cp_val != cp_val else round(float(cp_val), 4),
            }
        )
    return out


def _agg_ragas(scored: list[dict]) -> dict:
    f_vals = [x["faithfulness"] for x in scored if x.get("faithfulness") is not None]
    cp_vals = [x["context_precision"] for x in scored if x.get("context_precision") is not None]
    return {
        "faithfulness": round(sum(f_vals) / len(f_vals), 4) if f_vals else None,
        "context_precision": round(sum(cp_vals) / len(cp_vals), 4) if cp_vals else None,
        "n": len(scored),
    }


async def run_ragas_mode(run_id: str, runs_root: str = "evals/runs") -> dict:
    """Run RAGAS scoring on an existing run directory (one arm or two arms)."""
    run_dir = Path(runs_root) / run_id
    manifest_path = run_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else None
    )
    gen_files = sorted(
        p for p in run_dir.glob("*.jsonl") if not p.name.endswith(".judged.jsonl")
    )
    if not gen_files:
        raise FileNotFoundError(f"No generation JSONL files found in {run_dir}")

    s = get_settings()
    _, judge_meta = build_judge_client()
    if manifest is None:
        manifest = {"judge": judge_meta}
    else:
        manifest = {**manifest, "judge": judge_meta}
    arms_out: dict[str, dict] = {}
    for gf in gen_files:
        arm = gf.stem
        rows = list(latest_by_id(read_jsonl(gf)).values())
        samples = build_samples(rows)
        scored = score(samples, s)
        arms_out[arm] = {"aggregate": _agg_ragas(scored), "per_item": scored}

    if len(arms_out) == 1:
        only_arm = next(iter(arms_out.values()))
        return {
            "mode": "ragas",
            "run_id": run_id,
            "manifest": manifest,
            "aggregate": only_arm["aggregate"],
            "per_item": only_arm["per_item"],
        }

    # Two arms: compute paired bootstrap CIs
    arm_names = list(arms_out.keys())
    off_name = "reflection_off" if "reflection_off" in arms_out else arm_names[0]
    on_name = "reflection_on" if "reflection_on" in arms_out else arm_names[1]
    off_map = {x["id"]: x for x in arms_out[off_name]["per_item"]}
    on_map = {x["id"]: x for x in arms_out[on_name]["per_item"]}

    paired: dict[str, dict] = {}
    for metric in ("faithfulness", "context_precision"):
        diffs = [
            on_map[k][metric] - off_map[k][metric]
            for k in off_map
            if k in on_map
            and off_map[k].get(metric) is not None
            and on_map[k].get(metric) is not None
        ]
        paired[metric] = {"n_paired": len(diffs), "ci": paired_bootstrap_ci(diffs)}

    return {
        "mode": "ragas",
        "run_id": run_id,
        "manifest": manifest,
        "aggregate": arms_out[on_name]["aggregate"],
        "arms": arms_out,
        "paired": paired,
    }
