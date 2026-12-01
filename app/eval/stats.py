"""Pure statistical functions for evaluation: bootstrap CI, Wilson, AUROC, Cohen's kappa."""

from __future__ import annotations

import math
import random


def _percentile(sorted_vals: list[float], p: float) -> float:
    idx = p * (len(sorted_vals) - 1)
    lo_i = int(idx)
    hi_i = min(lo_i + 1, len(sorted_vals) - 1)
    frac = idx - lo_i
    return sorted_vals[lo_i] * (1 - frac) + sorted_vals[hi_i] * frac


def paired_bootstrap_ci(
    diffs: list[float],
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Percentile bootstrap CI for paired differences, deterministic for a given seed."""
    n = len(diffs)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    mean = sum(diffs) / n
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = rng.choices(diffs, k=n)
        means.append(sum(sample) / n)
    means.sort()
    lo = _percentile(means, alpha / 2)
    hi = _percentile(means, 1.0 - alpha / 2)
    return {
        "mean": round(mean, 4),
        "lo": round(lo, 4),
        "hi": round(hi, 4),
        "n": n,
    }


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> dict:
    """Wilson score 95% confidence interval for a binomial proportion k / n."""
    if n <= 0:
        return {"p": None, "lo": None, "hi": None, "k": k, "n": n}
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return {
        "p": round(p, 4),
        "lo": round(max(0.0, center - half), 4),
        "hi": round(min(1.0, center + half), 4),
        "k": k,
        "n": n,
    }


def auroc(positives: list[float], negatives: list[float]) -> float | None:
    """Area Under ROC Curve via exact Mann-Whitney U statistic."""
    if not positives or not negatives:
        return None
    total = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                total += 1.0
            elif pos == neg:
                total += 0.5
    return round(total / (len(positives) * len(negatives)), 4)


def cohens_kappa(y1: list[bool | int], y2: list[bool | int]) -> float | None:
    """Cohen's kappa for two sequences of categorical labels.

    Returns None if inputs are empty or if expected agreement is 1.0
    (degenerate single-class case).
    """
    if len(y1) != len(y2):
        raise ValueError("y1 and y2 must have the same length")
    n = len(y1)
    if n == 0:
        return None
    po = sum(1 for a, b in zip(y1, y2, strict=True) if a == b) / n
    classes = set(y1) | set(y2)
    pe = sum(
        (sum(1 for a in y1 if a == c) / n) * (sum(1 for b in y2 if b == c) / n)
        for c in classes
    )
    if pe >= 1.0:
        return None
    return round((po - pe) / (1.0 - pe), 4)
