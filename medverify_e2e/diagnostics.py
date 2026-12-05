"""Step-1 diagnostics (read-only on results): corpus leakage check, retrieval diagnostics, splits.

Archives Experiment V1 by COPYING (never moving or overwriting) into results/e2e/v1/.
Usage: python -m medverify_e2e.diagnostics
"""
from __future__ import annotations

import collections
import json
import re
import shutil

from . import data, evaluate as ev

V1 = data.OUT / "v1"


def archive_v1(run_path):
    V1.mkdir(parents=True, exist_ok=True)
    for src in (run_path, data.OUT / "summary.json"):
        dst = V1 / src.name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    return sorted(p.name for p in V1.iterdir())


def leakage_check() -> dict:
    raw = data._raw()
    sections = collections.Counter(l for r in raw.values() for l in r["LABELS"])
    concl = [p for p, r in raw.items() if any(l.upper().startswith("CONCLUSION") for l in r["LABELS"])]
    # does the model-facing abstract text contain the dataset's own long answer verbatim?
    corp = data.corpus()
    overlap = 0
    for p, r in raw.items():
        la = r["LONG_ANSWER"].strip()
        if la and la[:80] in corp[p]:
            overlap += 1
    return {"section_label_counts": dict(sections.most_common()),
            "questions_with_CONCLUSION_section_in_contexts": len(concl),
            "long_answer_prefix_found_in_model_facing_text": overlap,
            "n_questions": len(raw)}


def split_info() -> dict:
    g = data.gold()
    ids = data.subset(300)
    dev, held = ids[:100], ids[200:300]
    first200 = ids[:200]
    return {"dev_first100": dict(collections.Counter(g[p] for p in dev)),
            "v1_first200": dict(collections.Counter(g[p] for p in first200)),
            "heldout_200_299": dict(collections.Counter(g[p] for p in held)),
            "heldout_overlaps_v1_200": len(set(held) & set(first200)),
            "dev_is_prefix_of_v1": dev == first200[:100]}


def retrieval_diagnostics(rows: list[dict]) -> dict:
    n = len(rows)
    c1_hit = sum(r["pmid"] in [d["pmid"] for d in r["c1"]["retrieved"]] for r in rows)
    claims = [(r, c) for r in rows for c in r["c2"]["claims"]]
    hit = [(r, c) for r, c in claims if r["pmid"] in [d["pmid"] for d in c["retrieved"]]]
    miss = [(r, c) for r, c in claims if (r, c) not in hit]
    rank1 = sum(c["retrieved"][0]["pmid"] == r["pmid"] for r, c in claims)
    vd = lambda xs: dict(collections.Counter(c["verdict"] for _, c in xs))
    # when the own abstract IS retrieved, did the verifier cite it?
    cited_own = sum(c["pmid"] == r["pmid"] for r, c in hit if c["pmid"])
    cited_other = sum(c["pmid"] != r["pmid"] for r, c in hit if c["pmid"])
    return {
        "n_questions": n,
        "c1_own_abstract_in_top3": c1_hit, "c1_own_abstract_in_top3_pct": round(c1_hit / n, 3),
        "c2_n_claims": len(claims),
        "c2_claim_own_abstract_in_top3": len(hit),
        "c2_claim_own_abstract_in_top3_pct": round(len(hit) / len(claims), 3),
        "c2_claim_own_abstract_rank1_pct": round(rank1 / len(claims), 3),
        "c2_verdicts_when_own_abstract_retrieved": vd(hit),
        "c2_verdicts_when_own_abstract_NOT_retrieved": vd(miss),
        "c2_verifier_cited_own_abstract": cited_own,
        "c2_verifier_cited_other_abstract_despite_own_retrieved": cited_other,
        "note": "own-abstract membership is a retrieval proxy; it does NOT show a retrieved "
                "passage supports a claim. Support is measured by the grounding judge (next step).",
    }


def main():
    p = ev.latest_run()
    rows = ev.load_run(p)
    out = {"run": p.name, "archived_v1_files": archive_v1(p),
           "leakage": leakage_check(), "splits": split_info(),
           "retrieval": retrieval_diagnostics(rows)}
    (V1 / "diagnostics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
