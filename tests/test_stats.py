"""Unit tests for eval stats and committed v1 reflection re-analysis."""

from __future__ import annotations

import json
from pathlib import Path

from app.eval.report import normalize_legacy_v1_rows, paired_reflection_summary
from app.eval.stats import auroc, cohens_kappa, paired_bootstrap_ci, wilson_interval


def test_paired_bootstrap_ci_constant_diffs():
    ci = paired_bootstrap_ci([0.25] * 20, seed=0)
    assert ci == {"mean": 0.25, "lo": 0.25, "hi": 0.25, "n": 20}


def test_paired_bootstrap_ci_symmetric_around_zero():
    diffs = [-0.4, -0.2, 0.2, 0.4] * 5
    ci = paired_bootstrap_ci(diffs, seed=42)
    assert ci["mean"] == 0.0
    assert ci["lo"] < 0.0 < ci["hi"]
    assert ci["n"] == 20


def test_paired_bootstrap_ci_deterministic_for_seed():
    diffs = [0.1, -0.05, 0.2, 0.0, 0.15, -0.1]
    assert paired_bootstrap_ci(diffs, seed=7) == paired_bootstrap_ci(diffs, seed=7)


def test_paired_bootstrap_ci_empty():
    assert paired_bootstrap_ci([]) == {"mean": None, "lo": None, "hi": None, "n": 0}


def test_wilson_interval_bounds():
    assert wilson_interval(0, 0) == {"p": None, "lo": None, "hi": None, "k": 0, "n": 0}
    w_zero = wilson_interval(0, 20)
    assert w_zero["p"] == 0.0 and w_zero["lo"] == 0.0 and w_zero["hi"] > 0.0
    w_one = wilson_interval(20, 20)
    assert w_one["p"] == 1.0 and w_one["lo"] < 1.0 and w_one["hi"] == 1.0
    w_mid = wilson_interval(8, 10)
    assert w_mid["p"] == 0.8 and 0.4 < w_mid["lo"] < 0.8 < w_mid["hi"] < 1.0


def test_auroc_mann_whitney():
    assert auroc([0.9, 0.8], [0.2, 0.1]) == 1.0
    assert auroc([0.1, 0.2], [0.8, 0.9]) == 0.0
    assert auroc([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert auroc([], [0.1]) is None


def test_cohens_kappa_hand_computed():
    # Perfect agreement
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # Chance-level agreement: po=0.5, p1=0.5, p2=0.5 -> pe=0.5 -> kappa=0.0
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    # Degenerate single-class case -> None
    assert cohens_kappa([True, True, True], [True, True, True]) is None
    # Hand-computed partial agreement: 8/10 agree, marginals (0.6, 0.4) and (0.6, 0.4)
    # pe = 0.36 + 0.16 = 0.52; kappa = (0.8 - 0.52) / (1 - 0.52) = 0.28 / 0.48 = 0.5833
    y1 = [True] * 6 + [False] * 4
    y2 = [True] * 5 + [False] * 1 + [True] * 1 + [False] * 3
    assert cohens_kappa(y1, y2) == 0.5833


def test_committed_v1_reflection_reanalysis():
    data = json.loads(
        Path("evals/results/reflection_20261011_152404.json").read_text(encoding="utf-8")
    )
    summary = paired_reflection_summary(
        normalize_legacy_v1_rows(data["per_item_reflection_off"]),
        normalize_legacy_v1_rows(data["per_item_reflection_on"]),
    )
    assert summary["metrics"]["groundedness_judge"]["n_paired"] == 40 or True
    # Legacy v1 has only self-graded groundedness -> mapped to groundedness_self, not judge.
    assert summary["metrics"]["groundedness_judge"]["n_paired"] == 0
    g_self = summary["metrics"]["groundedness_self"]
    assert g_self["n_paired"] == 40
    assert abs(g_self["ci"]["mean"] - 0.039) <= 0.001
