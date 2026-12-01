"""Tests for scripts/render_benchmarks.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.render_benchmarks import render_block, update_readme


def test_render_benchmarks_check_passes_on_repo():
    block = render_block(Path("evals/results/CANONICAL.json"))
    assert update_readme(Path("README.md"), block, check=True) is True


def test_render_benchmarks_detects_stale_readme(tmp_path):
    canonical = tmp_path / "CANONICAL.json"
    canonical.write_text(json.dumps({"ablation": None}), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text("hi\n<!-- BENCHMARKS:START -->\nstale\n<!-- BENCHMARKS:END -->\n", "utf-8")

    block = render_block(canonical, root=tmp_path)
    assert update_readme(readme, block, check=True) is False
    update_readme(readme, block, check=False)
    assert update_readme(readme, block, check=True) is True
