"""Evaluation helpers shared by the CLI and the Streamlit app. Gold labels used here only."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from . import data

LABELS = ["yes", "no", "maybe"]
CLAIM_LABELS = ["supported", "contradicted", "not_addressed"]
ANN_PATH = data.OUT / "human_annotations.csv"      # V1 annotation file (V2 uses grounding/)


def latest_run(prefer_live: bool = True) -> Path | None:
    def newest(pat):
        return sorted(data.OUT.glob(pat), key=lambda p: p.stat().st_mtime)
    files = newest("run_live_*.jsonl") if prefer_live else []
    if not files:
        files = newest("run_mock_*.jsonl")
    return files[-1] if files else None


def load_run(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def decisions(rows: list[dict]) -> pd.DataFrame:
    g = data.gold()
    return pd.DataFrame([{
        "pmid": r["pmid"], "gold": g[r["pmid"]],
        "C0": r["c0"]["decision"], "C1": r["c1"]["decision"], "C2": r["c2"]["decision"],
    } for r in rows])


def metrics(df: pd.DataFrame) -> dict:
    out = {}
    for c in ["C0", "C1", "C2"]:
        out[c] = {"accuracy": float((df[c] == df.gold).mean()),
                  "macro_f1": float(f1_score(df.gold, df[c], labels=LABELS,
                                             average="macro", zero_division=0))}
    return out


def paired_bootstrap(df: pd.DataFrame, a: str, b: str, n: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        s = df.iloc[rng.integers(0, len(df), len(df))]
        fa = f1_score(s.gold, s[a], labels=LABELS, average="macro", zero_division=0)
        fb = f1_score(s.gold, s[b], labels=LABELS, average="macro", zero_division=0)
        d.append(fa - fb)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": float(np.mean(d)), "ci": [float(lo), float(hi)]}


def revision_effects(df: pd.DataFrame, a: str, b: str) -> dict:
    ra, rb = df[a] == df.gold, df[b] == df.gold
    return {"wrong_to_right": int((~ra & rb).sum()), "right_to_wrong": int((ra & ~rb).sum()),
            "wrong_to_wrong": int((~ra & ~rb & (df[a] != df[b])).sum()),
            "unchanged": int((df[a] == df[b]).sum())}


def overhead(rows: list[dict]) -> pd.DataFrame:
    recs = []
    for c in ["c0", "c1", "c2"]:
        us = [r[c]["usage"] for r in rows]
        recs.append({"condition": c.upper(),
                     "llm_calls": np.mean([u["calls"] for u in us]),
                     "input_tokens": np.mean([u["in_tok"] for u in us]),
                     "output_tokens": np.mean([u["out_tok"] for u in us]),
                     "cost_usd": np.mean([u["cost_usd"] for u in us]),
                     "latency_s": np.mean([u["latency_s"] for u in us])})
    return pd.DataFrame(recs)


def label_sample(rows: list[dict], n: int = 60, seed: int = 0) -> list[dict]:
    """V1 sampler: deterministic sample of atomic claims, spread over questions (max 2 per question)."""
    rng = random.Random(seed)
    pool = []
    for r in rows:
        cs = list(r["c2"]["claims"])
        rng.shuffle(cs)
        pool += [(r, c) for c in cs[:2]]
    rng.shuffle(pool)
    return [{"claim_key": f"{r['pmid']}_{c['id']}", "question": r["question"], "claim": c,
             "own_pmid": r["pmid"]} for r, c in pool[:n]]


def load_annotations() -> pd.DataFrame:
    if ANN_PATH.exists():
        return pd.read_csv(ANN_PATH)
    return pd.DataFrame(columns=["claim_key", "human_label", "note"])


def save_annotation(key: str, label: str, note: str):
    df = load_annotations()
    df = df[df.claim_key != key]
    df = pd.concat([df, pd.DataFrame([{"claim_key": key, "human_label": label, "note": note}])])
    data.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(ANN_PATH, index=False)


def judge_agreement(ann: pd.DataFrame, sample: list[dict]) -> dict | None:
    verd = {s["claim_key"]: s["claim"]["verdict"] for s in sample}
    a = ann[ann.claim_key.isin(verd)].copy()
    if len(a) < 2:
        return None
    a["judge"] = a.claim_key.map(verd)
    h, j = a.human_label, a.judge
    p, r, f, s = precision_recall_fscore_support(h, j, labels=CLAIM_LABELS, zero_division=0)
    return {"n": len(a), "agreement": float((h == j).mean()),
            "kappa": float(cohen_kappa_score(h, j, labels=CLAIM_LABELS)),
            "per_class": pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s},
                                      index=CLAIM_LABELS),
            "confusion": pd.DataFrame(confusion_matrix(h, j, labels=CLAIM_LABELS),
                                      index=[f"human:{x}" for x in CLAIM_LABELS],
                                      columns=[f"judge:{x}" for x in CLAIM_LABELS])}


def confusion(df: pd.DataFrame, c: str) -> dict:
    return {"labels": LABELS,
            "rows_gold_cols_pred": confusion_matrix(df.gold, df[c], labels=LABELS).tolist()}


def v2_claim_stats(rows: list[dict]) -> dict:
    """Runtime-verifier statistics for a V2 run (these are NOT the independent grounding labels)."""
    from collections import Counter
    cl = [c for r in rows for c in r["c2"]["claims"]]
    need = [c for c in cl if c["verdict"] in ("supported", "contradicted")]
    return {"claims": len(cl),
            "raw_verifier_verdicts": dict(Counter(c["verdict"] for c in cl)),
            "effective_verdicts": dict(Counter(c["effective_verdict"] for c in cl)),
            "evidence_records_checked": len(need),
            "evidence_invalid": sum(bool(c["evidence_flags"]) for c in need),
            "verifier_failures": sum(c.get("verify_failed", False) for c in cl),
            "final_statuses": dict(Counter(i["status"] for r in rows for i in r["c2"]["revision"])),
            "enforcement_overrides": dict(Counter(e["rule"] for r in rows
                                                  for e in r["c2"]["enforcement_log"]))}


def error_buckets(rows: list[dict]) -> dict[str, list[dict]]:
    """Retrieval misses and misleading evidence at claim level; over-correction at answer level."""
    g = data.gold()
    miss, mislead, over = [], [], []
    for r in rows:
        for c in r["c2"]["claims"]:
            ids = [d["pmid"] for d in c["retrieved"]]
            if r["pmid"] not in ids:
                miss.append({"row": r, "claim": c})
            if c["verdict"] in ("supported", "contradicted") and c["pmid"] and c["pmid"] != r["pmid"]:
                mislead.append({"row": r, "claim": c})
        if r["c0"]["decision"] == g[r["pmid"]] and r["c2"]["decision"] != g[r["pmid"]]:
            over.append({"row": r})
    return {"Retrieval misses": miss, "Misleading evidence": mislead, "Over-correction": over}


V2_DIR = data.OUT / "v2"
V2_HELDOUT = V2_DIR / "run_heldout_live_k3.jsonl"
V2_DEV = V2_DIR / "run_dev_live_k3.jsonl"          # development set, round 2 (tuned: not a result)


def summarize_run(p: Path) -> dict:
    rows = load_run(p)
    df = decisions(rows)
    ov = overhead(rows).drop(columns=["latency_s"])   # cached calls log 0 s: latency not reported
    res = {"run": p.name, "n": len(df), "metrics": metrics(df),
           "per_class_f1": {c: dict(zip(LABELS, map(float, f1_score(df.gold, df[c], labels=LABELS,
                                                                   average=None, zero_division=0))))
                            for c in ["C0", "C1", "C2"]},
           "predicted_distribution": {c: df[c].value_counts().to_dict() for c in ["C0", "C1", "C2"]},
           "confusion": {c: confusion(df, c) for c in ["C0", "C1", "C2"]},
           "c0_to_c2": revision_effects(df, "C0", "C2"), "c0_to_c1": revision_effects(df, "C0", "C1"),
           "c1_vs_c0": paired_bootstrap(df, "C1", "C0"), "c2_vs_c0": paired_bootstrap(df, "C2", "C0"),
           "c2_vs_c1": paired_bootstrap(df, "C2", "C1"),
           "overhead_per_question": ov.to_dict("records"),
           "gold_distribution": df.gold.value_counts().to_dict(),
           "bucket_counts": {k: len(v) for k, v in error_buckets(rows).items()}}
    if "revision" in rows[0]["c2"]:
        res["runtime_verifier_stats"] = v2_claim_stats(rows)
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Summarize a run file (gold labels used here only).")
    ap.add_argument("--run", default=str(V2_HELDOUT))
    a = ap.parse_args()
    p = Path(a.run)
    out = p.with_name(p.name.replace("run_", "summary_").replace(".jsonl", ".json"))
    res = summarize_run(p)
    out.write_text(json.dumps(res, indent=1))      # never overwrites an existing run or summary name
    print(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
