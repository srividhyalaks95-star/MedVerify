"""PubMedQA PQA-L loading. Gold labels are kept apart from model inputs.

Model-facing: `questions()` (text only) and `corpus()` (PMID -> abstract text, the
CONTEXTS only; the LONG_ANSWER conclusion is never exposed).
Evaluation-only: `gold()`.
Source file: data/ori_pqal.json (https://github.com/pubmedqa/pubmedqa, MIT).
"""
from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PQAL = ROOT / "medverify_e2e" / "data" / "ori_pqal.json"
OUT = ROOT / "results" / "e2e"


@lru_cache(maxsize=1)
def _raw() -> dict:
    return json.loads(PQAL.read_text())


def corpus() -> dict[str, str]:
    """PMID -> abstract text (no conclusion, no label)."""
    out = {}
    for pmid, r in _raw().items():
        out[pmid] = "\n".join(f"{l}: {c}" for l, c in zip(r["LABELS"], r["CONTEXTS"]))
    return out


def questions() -> dict[str, str]:
    return {p: r["QUESTION"] for p, r in _raw().items()}


def gold() -> dict[str, str]:
    """EVALUATION ONLY."""
    return {p: r["final_decision"] for p, r in _raw().items()}


def subset(n: int = 200, seed: int = 0) -> list[str]:
    """Fixed random subset (sorted PMIDs, seeded). The first 30 are the smoke set."""
    pm = sorted(_raw())
    random.Random(seed).shuffle(pm)
    return pm[:n]
