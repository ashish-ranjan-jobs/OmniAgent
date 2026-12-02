# OmniAgent Evaluation Methodology

Principle: numbers over adjectives. Every quality claim traces to an
artefact in `evals/results/` (JSON + Markdown) with an embedded run manifest,
reproducible from the CLI.

## 1. Corpus v2 and Golden Set v2

- **Corpus v2 (48 documents)**: `data/sample_corpus/` (24 core RAG/IR/LLM docs)
  plus `data/adversarial/` (24 vocabulary-overlapping distractor docs).
  Ingest both directories idempotently with `make seed-eval`.
- **Golden set v2 (`evals/golden/queries_v2.jsonl`)**: 254 labelled queries
  (202 answerable + 52 unanswerable), including all 57 v1 queries (`source: "v1"`).
  Every line conforms to:
  - `id`: `"q0001"`..`"q0254"`
  - `query`: question string
  - `expected_docs`: list of `<stem>` filenames (empty for unanswerables)
  - `unanswerable`: boolean
  - `answer_hint`: verbatim substring from an expected doc (`null` for unanswerables)
  - `absent_terms`: key terms verified absent from all 48 docs (unanswerables only)
  - `category`: one of `factoid`, `definition`, `comparison`, `multi_doc`,
    `identifier`, `paraphrase`, `near_miss_unanswerable`, `off_domain_unanswerable`
  - `source`: `v1` or `v2`
- Validated without DB/LLM via `tests/test_golden.py` (`app/eval/golden.py`).

## 2. Run files and Manifest

Generation and judging are decoupled so long runs are crash-safe and resumable:

- Generation appends one JSON line per item to `evals/runs/<run_id>/<arm>.jsonl`
  immediately upon completion (recording `answer`, `refused`, `refusal_reason`,
  `retrieval_confidence`, `evidence`, `self_verdicts`, `reflection_count`,
  `llm_calls`, `tokens_in`, `tokens_out`, `latency_ms`, `error`).
- `evals/runs/<run_id>/manifest.json` records: git SHA + dirty flag, UTC
  timestamp, host (platform, CPU model/count, RAM), generator models +
  `LLM_FAMILY`, judge model + `EVAL_JUDGE_FAMILY` + `same_family_judge`,
  per-arm settings snapshot, golden file path + SHA-256, and corpus
  fingerprint (document count, chunk count, SHA-256 over sorted chunk hashes).
- Every report in `evals/results/<mode>_<stamp>.{json,md}` embeds this manifest.

## 3. Independent Judge

Configured via `EVAL_JUDGE_BASE_URL`, `EVAL_JUDGE_MODEL`, `EVAL_JUDGE_API_KEY`,
`EVAL_JUDGE_TIMEOUT_S`, and `EVAL_JUDGE_FAMILY` (compared against `LLM_FAMILY`).
Judge calls use `temperature=0.0` and never route to the fallback backend.

- **Recommendation**: use a judge from a different model family than the
  generator (for example, `qwen2.5:7b` via Ollama, `qwen2.5:3b` on an 8 GB host,
  or any hosted OpenAI-compatible model).
- **Same-family fallback**: when `EVAL_JUDGE_*` is empty, judging falls back to
  the generator endpoint and every report emits `same_family_judge: true` plus
  a prominent warning banner.
- **Metrics (answerable, non-refused items)**:
  - `context_relevance`: 0/1 per passage.
  - `groundedness_judge`: judge extracts claims and verifies each against the
    numbered evidence (`TRIAD_GROUNDED`). Per-claim verdicts are saved for
    agreement audits. `groundedness_self` (from the graph's fact-checker) is
    reported only as a secondary column.
  - `answer_relevance`: 0/1.
- **Parse failures**: unparseable judge output gets one repair prompt; if still
  unparseable, `judge_errors` records the failure and the item is excluded from
  that metric (never defaulted to 0 or 1).
- **Refusals**: an answerable item that was refused counts as `false_refusal`
  (affects `answer_rate`, excluded from `groundedness_judge`). Unanswerable
  items score `correct_refusal = refused`.

## 4. Paired Bootstrap & Proportions (`--mode reflection`)

`--mode reflection` runs `reflection_off` (`MAX_REFLECTIONS=0`) and
`reflection_on` (configured budget), or reuses an existing run via `--run <id>`.

- Primary inference uses the **paired set** (items with valid scores in both
  arms): `n_paired`, exclusions by reason, mean OFF/ON, mean difference with
  10,000-resample percentile bootstrap 95% CI (`stats.paired_bootstrap_ci`),
  win/tie/loss counts, and a mechanical conclusion (`95% CI excludes 0` vs
  `95% CI includes 0`).
- `refusal_accuracy` and `answer_rate` per arm include Wilson 95% intervals.
- Unpaired aggregates appear only under `unpaired — not for inference`.

## 5. Abstention Curve (`--mode abstention-curve`)

Retrieval-only sweep over golden v2 (no LLM calls): computes round-0
`retrieval_confidence` (max cross-encoder score, or max `dense_similarity` if
rerank is disabled), Mann-Whitney `AUROC`, the full `(threshold, answer_rate,
refusal_accuracy)` curve, and recommends the highest `answer_rate` achieving
`refusal_accuracy >= 0.8`.

## 6. Judge–Human Agreement (`--mode export-labels`, `--mode judge-agreement`)

Blind labelling protocol:

1. Export a 50/50 stratified sample of claim verdicts:
   `python -m app.eval.runner --mode export-labels --run <run_id> --n 100 --seed 0`
   This writes `evals/human_labels/to_label_<run_id>.jsonl` (with
   `human_supported: null` and **no** judge label) and `key_<run_id>.jsonl`.
2. A human labeller fills in `human_supported` (`true`/`false`) without seeing
   the key file.
3. Score agreement:
   `python -m app.eval.runner --mode judge-agreement --labels evals/human_labels/to_label_<run_id>.jsonl`
   Refuses to run if any `human_supported` is `null`. Reports Cohen's κ,
   bootstrap 95% CI, confusion matrix, and `PASS`/`FAIL` against `κ >= 0.6`.

## 7. Optional RAGAS >= 0.2 Adapter

Install the optional extra: `pip install -e ".[eval]"`. Run:
`python -m app.eval.runner --mode ragas --run <run_id>`.
Scores `Faithfulness` and `LLMContextPrecisionWithoutReference` against the
configured judge endpoint (and computes paired bootstrap CIs when two arms are
present). Core installs and CI do not require `ragas`.

## 8. Resuming Long Runs & Expected CPU Runtime

- Running 254 items × 2 arms on a CPU 3B model typically takes **tens of hours**.
  Set `LLM_TIMEOUT_S=300` and resume interrupted runs with:
  `python -m app.eval.runner --mode reflection --resume <run_id> --max-item-retries 2`
- For smoke runs that exercise both answerable and unanswerable questions in
  proportion, use `--sample` rather than `--limit`:
  `python -m app.eval.runner --mode reflection --sample 12 --seed 0`
  (`--limit` remains available for slicing the prefix). Both `--mode triad`
  and `--mode reflection` restore `manifest["sample_ids"]` automatically on
  `--resume`.
- **Re-judging an existing run**: pass `--run <run_id>` with updated
  `EVAL_JUDGE_*` settings (e.g. `python -m app.eval.runner --mode reflection --run <run_id>`).
  Each judged row records its judge (`model`, `family`, `same_family_judge`),
  rows scored by a different judge are re-scored automatically, mixed-judge
  aggregation or label export is rejected, and `manifest.json` updates
  `manifest["judge"]` to the latest judge while keeping the full sequence
  (starting with `judge_history[0]` as the original judge) in `judge_history`.
- **v2 status**: not yet measured (no Postgres/Ollama in this environment).

## 9. Historical v1 Results (unpaired, self-judged)

Preserved for baseline comparison only — these v1 runs used a 24-doc corpus,
unpaired aggregates, and self-graded fact-checker verdicts:

- Retrieval ablation (`evals/results/ablation_20261010_093121.json`, top-8, n=12):
  dense `recall@5=1.0, MRR=1.0, p50=27.0 ms`; dense+bm25 `recall@5=1.0, MRR=0.9583, p50=24.2 ms`;
  dense+bm25+rerank `recall@5=1.0, MRR=1.0, p50=412.7 ms`. (Tight-budget top-3 run:
  `evals/results/ablation_20261010_093232.json`, rerank `p50=240.5 ms`.)
- Reflection v1 (`evals/results/reflection_20261011_152404.json`, 57 queries):
  unpaired groundedness `0.732 -> 0.762` (delta `+0.030`), `refusal_accuracy=0.0`
  (because the v1 refusal gate only counted chunks and retrieval always returned >= 5).
  Re-analysing its 40 paired items yields mean difference `+0.039`, 95% CI `[-0.086, +0.161]`.
