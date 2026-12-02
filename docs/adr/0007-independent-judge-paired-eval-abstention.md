# ADR-0007: Independent Judge, Paired Bootstrap Evaluation, and Confidence Abstention

## Status

Accepted

## Context

Phase 0 evaluation revealed three methodological flaws:

1. **Self-grading**: `groundedness` was scored using the graph's own
   `fact_checker` verdicts, which is also the optimisation target of the
   reflection loop.
2. **Unpaired / unpowered comparison**: reflection ON vs OFF compared unpaired
   aggregates without confidence intervals or exclusion accounting, and
   `n=49` answerables yielded wide uncertainty (`95% CI [-0.086, +0.161]`).
3. **Impossible refusal**: the synthesizer only checked `len(evidence) < 3`,
   while hybrid retrieval always returned 5+ chunks, yielding `0.0` refusal
   accuracy on unanswerables.

## Decision

1. **Decoupled generation & independent judging**: generation streams per-item
   JSONL under `evals/runs/<run_id>/` with a full `manifest.json` (git, host,
   models, settings, golden SHA-256, corpus fingerprint) and `--resume` support.
   Judging runs separately via `LLMClient.for_endpoint(..., temperature=0.0)`
   with configurable `EVAL_JUDGE_*` and `EVAL_JUDGE_FAMILY` (flagging
   `same_family_judge: true` when falling back to the generator).
2. **Paired bootstrap + Wilson intervals**: `app/eval/stats.py` computes
   deterministic percentile bootstrap 95% CIs on paired differences, Wilson 95%
   intervals on refusal/answer rates, Mann-Whitney AUROC, and Cohen's κ for
   blind human-judge agreement audits.
3. **Two-stage abstention**: round-0 `research_node` records
   `retrieval_confidence` (max rerank score, or max dense similarity) for the
   original query; `synthesizer_node` gates on `ABSTAIN_ENABLED` + thresholds
   before calling the LLM, and detects `INSUFFICIENT_CONTEXT` sentinels in
   both complete and streamed paths.

## Consequences

- Every quality claim in `README.md` is mechanically rendered from pinned JSON
  reports in `evals/results/CANONICAL.json` and checked in CI.
- Long CPU evaluation runs can crash and resume without losing completed items.
- Abstention ships disabled (`ABSTAIN_ENABLED=false`) until calibrated on a live
  corpus via `--mode abstention-curve`.
