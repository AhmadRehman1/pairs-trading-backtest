"""
Which selection specification a research run uses, and where its results go.

    --spec corrected   (default) pair-level Sidak p-value, results under results/corrected/
    --spec original    Studies 1-3 as first run, results in their original places
    --spec original_rerun   the original selection rerun on today's data cache, results
                       under results/original_rerun/ (so the published originals stay
                       untouched, and original vs corrected can be compared on identical data)

The original results are kept, unmodified, as the original specification. See
docs/correction_orientation.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPECS = ("corrected", "original", "original_rerun")


def from_argv(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    for i, a in enumerate(argv):
        if a == "--spec" and i + 1 < len(argv):
            spec = argv[i + 1]
            break
        if a.startswith("--spec="):
            spec = a.split("=", 1)[1]
            break
    else:
        spec = "corrected"
    if spec not in SPECS:
        raise SystemExit(f"--spec must be one of {SPECS}, not {spec!r}")
    return spec


def pair_pvalue(spec: str) -> str:
    return "sidak" if spec == "corrected" else "original"   # original, original_rerun


def results_dir(spec: str, study: str) -> Path:
    """study: 'study1', 'study2', 'study3', 'synthesis'."""
    if spec == "original":
        return ROOT / "results" / {"study1": "", "study2": "study2", "study3": "study3",
                                   "synthesis": "synthesis"}[study]
    return ROOT / "results" / spec / study


def cache_suffix(spec: str) -> str:
    return "" if spec == "original" else f"_{spec}"
