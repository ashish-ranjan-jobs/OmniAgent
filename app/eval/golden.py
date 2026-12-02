"""Golden set loader and validator (v1 and v2 schemas)."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ALLOWED_CATEGORIES = frozenset(
    {
        "factoid",
        "definition",
        "comparison",
        "multi_doc",
        "identifier",
        "paraphrase",
        "near_miss_unanswerable",
        "off_domain_unanswerable",
    }
)
ALLOWED_SOURCES = frozenset({"v1", "v2"})


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_golden(path: str | Path) -> list[dict]:
    items: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_corpus_texts(
    corpus_dirs: tuple[str | Path, ...] = ("data/sample_corpus", "data/adversarial"),
) -> dict[str, str]:
    """Map doc stem -> full markdown text across all corpus directories."""
    docs: dict[str, str] = {}
    for d in corpus_dirs:
        p = Path(d)
        if not p.exists():
            continue
        for md in sorted(p.glob("*.md")):
            docs[md.stem] = md.read_text(encoding="utf-8")
    return docs


def validate_golden_v2(
    items: list[dict],
    corpus_dirs: tuple[str | Path, ...] = ("data/sample_corpus", "data/adversarial"),
) -> list[str]:
    """Validate golden v2 items against schema and corpus invariants. Returns errors."""
    errors: list[str] = []
    docs = load_corpus_texts(corpus_dirs)
    norm_docs = {stem: _norm_ws(txt) for stem, txt in docs.items()}
    all_corpus_text = "\n".join(norm_docs.values())

    seen_ids: set[str] = set()
    seen_queries: set[str] = set()
    doc_coverage: dict[str, int] = {stem: 0 for stem in docs}

    answerable_count = 0
    unanswerable_count = 0
    identifier_count = 0
    multi_doc_count = 0
    near_miss_count = 0

    for idx, item in enumerate(items):
        qid = item.get("id")
        query = item.get("query", "")
        if not qid or not isinstance(qid, str):
            errors.append(f"item {idx}: missing id")
        elif qid in seen_ids:
            errors.append(f"duplicate id: {qid}")
        else:
            seen_ids.add(qid)

        q_norm = _norm_ws(query)
        if not q_norm:
            errors.append(f"{qid}: empty query")
        elif q_norm in seen_queries:
            errors.append(f"{qid}: duplicate query: {query!r}")
        else:
            seen_queries.add(q_norm)

        cat = item.get("category")
        if cat not in ALLOWED_CATEGORIES:
            errors.append(f"{qid}: invalid category {cat!r}")

        src = item.get("source")
        if src not in ALLOWED_SOURCES:
            errors.append(f"{qid}: invalid source {src!r}")

        unans = bool(item.get("unanswerable"))
        expected = item.get("expected_docs") or []

        if unans:
            unanswerable_count += 1
            if cat == "near_miss_unanswerable":
                near_miss_count += 1
            if expected:
                errors.append(f"{qid}: unanswerable item has non-empty expected_docs")
            if item.get("answer_hint") is not None:
                errors.append(f"{qid}: unanswerable item must have answer_hint=null")
            absent = item.get("absent_terms") or []
            if not absent:
                errors.append(f"{qid}: unanswerable item missing absent_terms")
            for term in absent:
                if _norm_ws(term) in all_corpus_text:
                    errors.append(f"{qid}: absent_term {term!r} found in corpus")
        else:
            answerable_count += 1
            if cat == "identifier":
                identifier_count += 1
            if cat == "multi_doc":
                multi_doc_count += 1
            if not expected:
                errors.append(f"{qid}: answerable item has empty expected_docs")
            for stem in expected:
                if stem not in norm_docs:
                    errors.append(f"{qid}: expected_doc {stem!r} not found in corpus")
                else:
                    doc_coverage[stem] += 1
            hint = item.get("answer_hint")
            if not hint or not isinstance(hint, str):
                errors.append(f"{qid}: answerable item missing answer_hint")
            else:
                hint_norm = _norm_ws(hint)
                if not any(hint_norm in norm_docs.get(s, "") for s in expected):
                    errors.append(
                        f"{qid}: answer_hint {hint!r} not found in expected_docs {expected}"
                    )

    if answerable_count < 200:
        errors.append(f"need >= 200 answerables, got {answerable_count}")
    if unanswerable_count < 50:
        errors.append(f"need >= 50 unanswerables, got {unanswerable_count}")
    if identifier_count < 30:
        errors.append(f"need >= 30 identifier queries, got {identifier_count}")
    if multi_doc_count < 20:
        errors.append(f"need >= 20 multi_doc queries, got {multi_doc_count}")
    if near_miss_count < 25:
        errors.append(f"need >= 25 near_miss_unanswerable queries, got {near_miss_count}")

    for stem, count in doc_coverage.items():
        if count < 3:
            errors.append(f"doc {stem!r} has only {count} queries (need >= 3)")

    return errors


def stratified_sample(golden: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Deterministically sample `n` items preserving answerable/unanswerable mix.

    Guarantees at least 1 answerable and 1 unanswerable when n >= 2 and both
    strata are non-empty.
    """
    if n <= 0 or n >= len(golden):
        return list(golden)

    ans = [x for x in golden if not x.get("unanswerable")]
    unans = [x for x in golden if x.get("unanswerable")]
    if not ans or not unans:
        rng = random.Random(seed)
        pool = list(golden)
        rng.shuffle(pool)
        return pool[:n]

    n_unans = round(n * len(unans) / len(golden))
    if n >= 2:
        n_unans = max(1, min(len(unans), n - 1, n_unans))
    else:
        n_unans = min(len(unans), n_unans)
    n_ans = min(len(ans), n - n_unans)

    rng = random.Random(seed)
    ans_pool = list(ans)
    unans_pool = list(unans)
    rng.shuffle(ans_pool)
    rng.shuffle(unans_pool)
    picked = ans_pool[:n_ans] + unans_pool[:n_unans]
    rng.shuffle(picked)
    return picked
