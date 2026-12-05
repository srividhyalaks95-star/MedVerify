"""Independent grounding evaluation of the final answers of C0, C1 and C2 (held-out only).

An LLM judge with its OWN prompt (not the runtime verifier's) labels every claim of every
condition's final answer as supported / contradicted / not_addressed against two evidence sources:
  gold      the question's own PubMedQA abstract (CONTEXTS text only; no labels, no long answer)
  retrieved the top-3 BM25 abstracts retrieved with the QUESTION as query
Both sources are identical for all three conditions. The judge never sees the PubMedQA gold
decision, the runtime verifier's verdicts, the condition, or any citation.

Claims judged
  C0  the claims extracted from the C0 draft (already in the run file)
  C1  claims extracted from the C1 answer with the SAME extraction prompt as the runtime pipeline
  C2  the claims of the final answer: supported, unverified and corrected (corrected text) claims.
      Removed claims are kept in the records but excluded from final-answer rates. The ORIGINAL
      text of every C2 claim is also judged (it is the C0 claim), for revision analysis.
The judge's labels live in `gold_label` / `retrieved_label`; the runtime verifier's fields live in
the separate `runtime` block of each C2 record.

Usage
  python -m medverify_e2e.grounding --mode live            # judge + sample + summary
  python -m medverify_e2e.grounding --report               # after human annotation
Dev run files are refused. Mock mode writes to grounding_mock/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np

from .llm import LLM

from . import data
from .pipeline import S_EXTRACT, SYS_EXTRACT, _obj, fmt_docs
from .retrieve import get_index

V2 = data.OUT / "v2"
RUN_DEFAULT = V2 / "run_heldout_live_k3.jsonl"
LABELS = ["supported", "contradicted", "not_addressed"]
SOURCES = ["gold", "retrieved"]
CONDS = ["C0", "C1", "C2"]
VERSION = "grounding_v1"

SYS_GROUND_JUDGE = (
    "You are an independent evaluator of factual grounding. You get a medical research question, "
    "ONE claim taken from an answer, and one or more PubMed abstracts as evidence. Decide using "
    "ONLY the abstracts. Ignore your own knowledge and ignore whether the claim sounds plausible.\n"
    "Labels:\n"
    "- supported: everything the claim asserts is stated in an abstract or follows directly from "
    "what it states.\n"
    "- contradicted: an abstract states something that conflicts with the claim (for example the "
    "opposite direction of effect, or a different number).\n"
    "- not_addressed: the abstracts do not settle the claim. The claim may be true or false in "
    "general; missing information is NOT a contradiction. Use this also when only part of the "
    "claim is covered and the rest is not.\n"
    "If one part of the claim is contradicted, label it contradicted.\n"
    "evidence_pmid: the PMID of the abstract that decides the label, or an empty string for "
    "not_addressed. Give a one-sentence explanation of at most 25 words."
)
S_JUDGE = _obj({"label": {"type": "string", "enum": LABELS},
                "evidence_pmid": {"type": "string"},
                "explanation": {"type": "string"}})


def _h(t: str) -> str:
    return hashlib.sha1(t.encode()).hexdigest()[:10]


def claim_key(pmid: str, text: str) -> str:
    return f"{pmid}|{_h(text)}"


# ------------------------------------------------------------------ claim records
def build_claims(rows: list[dict], c1_claims: dict[str, list[str]]) -> list[dict]:
    recs = []
    for r in rows:
        p = r["pmid"]
        for c in r["c2"]["claims"]:                       # C0: claims of the draft
            recs.append({"question_id": p, "condition": "C0", "claim_id": c["id"],
                         "claim_text": c["text"], "in_final_answer": True})
        for i, t in enumerate(c1_claims.get(p, []), 1):   # C1
            recs.append({"question_id": p, "condition": "C1", "claim_id": f"B{i}",
                         "claim_text": t, "in_final_answer": True})
        for it in r["c2"]["revision"]:                    # C2: original / corrected / removed kept
            st = it["status"]
            final = it["text"] if st == "corrected" else it["original_text"]
            recs.append({"question_id": p, "condition": "C2", "claim_id": it["claim_id"],
                         "claim_text": "" if st == "removed" else final,
                         "original_claim_text": it["original_text"],
                         "in_final_answer": st != "removed",
                         "runtime": {"status": st, "verifier_verdict": it["verdict"],
                                     "effective_verdict": it["effective_verdict"]}})
    return recs


def judge_units(recs: list[dict]) -> list[tuple[str, str]]:
    u = {}
    for r in recs:
        if r["in_final_answer"]:
            u[(r["question_id"], r["claim_text"])] = 1
        if "original_claim_text" in r:
            u[(r["question_id"], r["original_claim_text"])] = 1
    return sorted(u)


# ------------------------------------------------------------------ judge
def evidence(source: str, pmid: str, question: str, corp: dict, idx) -> list[dict]:
    if source == "gold":
        return [{"pmid": pmid, "abstract": corp[pmid]}]
    return idx.search(question, 3)


def judge_one(llm: LLM, question: str, pmid: str, text: str, source: str, corp, idx) -> dict:
    docs = evidence(source, pmid, question, corp, idx)
    shown = [d["pmid"] for d in docs]
    user = f"Question: {question}\n\nClaim: {text}\n\nAbstracts:\n{fmt_docs(docs)}"
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rec = {"judge_key": f"{claim_key(pmid, text)}|{source}", "question_id": pmid,
           "claim_text": text, "source": source, "evidence_pmids": shown,
           "evaluator_model": llm.model, "temperature": llm.temperature,
           "evaluation_timestamp": ts, "grounding_version": VERSION}
    try:
        o = llm.call(f"ground_{source}", SYS_GROUND_JUDGE, user, S_JUDGE, "ground")
        raw = {k: v for k, v in o.items() if k != "_usage"}
        rec.update({"label": raw["label"], "raw_response": raw, "error": None,
                    "usage": o["_usage"]})
        if raw["label"] != "not_addressed" and raw["evidence_pmid"] not in shown:
            rec["flag"] = "evidence_pmid_not_in_evidence"
    except RuntimeError as e:                              # reported, never retried here
        rec.update({"label": "judge_failed", "raw_response": None, "error": str(e), "usage": None})
    return rec


# ------------------------------------------------------------------ summary
def _label(res: dict, pmid: str, text: str, source: str) -> str | None:
    r = res.get(f"{claim_key(pmid, text)}|{source}")
    return r["label"] if r else None


def attach_labels(recs: list[dict], res: dict) -> None:
    for r in recs:
        p = r["question_id"]
        for s in SOURCES:
            r[f"{s}_label"] = _label(res, p, r["claim_text"], s) if r["in_final_answer"] else None
            if "original_claim_text" in r:
                r[f"original_{s}_label"] = _label(res, p, r["original_claim_text"], s)
            ev = res.get(f"{claim_key(p, r['claim_text'])}|{s}") if r["in_final_answer"] else None
            r[f"{s}_evidence"] = ({"pmids": ev["evidence_pmids"],
                                   "cited_pmid": (ev["raw_response"] or {}).get("evidence_pmid", ""),
                                   "explanation": (ev["raw_response"] or {}).get("explanation", ""),
                                   "judge_key": ev["judge_key"]} if ev else None)


def _counts(recs, cond, source, qids):
    arr = np.zeros((len(qids), 3))
    pos = {q: i for i, q in enumerate(qids)}
    failed = 0
    for r in recs:
        if r["condition"] != cond or not r["in_final_answer"]:
            continue
        lab = r[f"{source}_label"]
        if lab in LABELS:
            arr[pos[r["question_id"]], LABELS.index(lab)] += 1
        else:
            failed += 1
    return arr, failed


def summarize(recs: list[dict], qids: list[str], boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(qids), (boot, len(qids)))
    out = {}
    for s in SOURCES:
        arrs, block = {}, {}
        for c in CONDS:
            a, failed = _counts(recs, c, s, qids)
            arrs[c] = a
            tot = a.sum(0)
            b = a[ix].sum(1)
            sh = b / np.maximum(b.sum(1, keepdims=True), 1)
            lo, hi = np.percentile(sh, [2.5, 97.5], axis=0)
            block[c] = {"n_claims": int(tot.sum()), "judge_failed": failed,
                        "counts": dict(zip(LABELS, map(int, tot))),
                        "shares": dict(zip(LABELS, map(float, tot / max(tot.sum(), 1)))),
                        "share_ci95": {l: [float(lo[i]), float(hi[i])] for i, l in enumerate(LABELS)},
                        "answers_with_any_contradicted": int((a[:, 1] > 0).sum()),
                        "answers_with_any_claims": int((a.sum(1) > 0).sum())}
        def share(c, j):
            b = arrs[c][ix].sum(1)
            return b[:, j] / np.maximum(b.sum(1), 1)
        diffs = {}
        for a_, b_ in (("C2", "C0"), ("C2", "C1")):
            for j, l in enumerate(LABELS):
                d = share(a_, j) - share(b_, j)
                pt = (arrs[a_].sum(0)[j] / max(arrs[a_].sum(), 1)
                      - arrs[b_].sum(0)[j] / max(arrs[b_].sum(), 1))
                diffs[f"{a_}-{b_}:{l}"] = {"diff": float(pt),
                                           "ci95": [float(np.percentile(d, 2.5)),
                                                    float(np.percentile(d, 97.5))]}
        block["paired_share_differences"] = diffs
        out[s] = block
    # C2: runtime status vs independent judge label (final-answer claims), and original-claim analysis
    x, y = {}, {}
    for s in SOURCES:
        x[s] = defaultdict(Counter)
        y[s] = defaultdict(Counter)
        for r in recs:
            if r["condition"] != "C2":
                continue
            st = r["runtime"]["status"]
            if r["in_final_answer"]:
                x[s][st][r[f"{s}_label"]] += 1
            y[s][st][r.get(f"original_{s}_label")] += 1
    return {"grounding": out,
            "c2_runtime_status_vs_judge_final_claims": {s: {k: dict(v) for k, v in x[s].items()} for s in SOURCES},
            "c2_original_claims_by_runtime_status_vs_judge": {s: {k: dict(v) for k, v in y[s].items()} for s in SOURCES}}


# ------------------------------------------------------------------ human annotation sample
def draw_sample(recs: list[dict], seed: int = 0, target: int = 60) -> tuple[list[dict], list[dict], dict]:
    """~10 supported / 5 contradicted / 5 not_addressed per condition where available.

    Strata use the GOLD-evidence judge label. Unique claims (question, text) are deduplicated:
    a claim shared by C0 and C2 is drawn once and counts for every condition containing it.
    Round-robin over conditions with slot pattern S,S,C,N (10:5:5) until `target` unique claims;
    max 2 claims per question. Contradicted slots that run out of candidates are skipped.
    """
    uniq = {}
    for r in recs:
        if not r["in_final_answer"] or r["gold_label"] not in LABELS:
            continue
        k = claim_key(r["question_id"], r["claim_text"])
        u = uniq.setdefault(k, {"claim_key": k, "question_id": r["question_id"],
                                "claim": r["claim_text"], "conditions": set(),
                                "gold": r["gold_label"], "retrieved": r["retrieved_label"]})
        u["conditions"].add(r["condition"])
    rng = random.Random(seed)
    pool = {c: {l: [] for l in LABELS} for c in CONDS}
    for k in sorted(uniq):
        for c in uniq[k]["conditions"]:
            pool[c][uniq[k]["gold"]].append(k)
    for c in CONDS:
        for l in LABELS:
            rng.shuffle(pool[c][l])
    pattern = ["supported", "supported", "contradicted", "not_addressed"]
    chosen, per_q = [], Counter()
    while len(chosen) < target:
        progressed = False
        for c in CONDS:
            for lab in pattern:
                if len(chosen) >= target:
                    break
                for k in pool[c][lab]:
                    if k not in chosen and per_q[uniq[k]["question_id"]] < 2:
                        chosen.append(k)
                        per_q[uniq[k]["question_id"]] += 1
                        progressed = True
                        break
        if not progressed:
            break
    rng.shuffle(chosen)
    corp, qs = data.corpus(), data.questions()
    items, key = [], []
    for i, k in enumerate(chosen, 1):
        u = uniq[k]
        iid = f"H{i:02d}"
        items.append({"item_id": iid, "question": qs[u["question_id"]], "claim": u["claim"],
                      "abstract": corp[u["question_id"]]})
        key.append({"item_id": iid, "claim_key": k, "question_id": u["question_id"],
                    "claim": u["claim"], "conditions": sorted(u["conditions"]),
                    "judge_gold_label": u["gold"], "judge_retrieved_label": u["retrieved"]})
    got = {c: Counter(uniq[k]["gold"] for k in chosen if c in uniq[k]["conditions"]) for c in CONDS}
    info = {"n_unique": len(chosen), "target": target, "seed": seed,
            "per_condition_label_counts": {c: dict(got[c]) for c in CONDS},
            "available_unique_by_condition_label": {c: {l: len(pool[c][l]) for l in LABELS} for c in CONDS}}
    return items, key, info


# ------------------------------------------------------------------ agreement (after annotation)
def agreement(out_dir) -> dict:
    import pandas as pd
    from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
    ann = pd.read_csv(out_dir / "human_annotations.csv")
    ann = ann.drop_duplicates("item_id", keep="last")
    key = {k["item_id"]: k for k in json.loads((out_dir / "annotation_key.json").read_text())}
    ann = ann[ann.item_id.isin(key)]
    if len(ann) < 2:
        raise SystemExit("fewer than 2 annotations")
    h = ann.human_label.tolist()
    j = [key[i]["judge_gold_label"] for i in ann.item_id]
    p, r, f, s = precision_recall_fscore_support(h, j, labels=LABELS, zero_division=0)
    res = {"n_annotated": len(h), "n_in_sample": len(key),
           "agreement": float(np.mean([a == b for a, b in zip(h, j)])),
           "cohen_kappa": float(cohen_kappa_score(h, j, labels=LABELS)),
           "per_class_judge_vs_human": {l: {"precision": float(p[i]), "recall": float(r[i]),
                                            "f1": float(f[i]), "human_support": int(s[i])}
                                        for i, l in enumerate(LABELS)},
           "confusion_rows_human_cols_judge": {"labels": LABELS,
                                               "matrix": confusion_matrix(h, j, labels=LABELS).tolist()},
           "validates": "gold-evidence judge only (annotator saw the gold abstract)"}
    per = {}
    for c in CONDS:
        ids = [i for i in ann.item_id if c in key[i]["conditions"]]
        hh = ann.set_index("item_id").loc[ids, "human_label"].tolist()
        jj = [key[i]["judge_gold_label"] for i in ids]
        per[c] = {"n": len(ids), "agreement": float(np.mean([a == b for a, b in zip(hh, jj)])) if ids else None}
    res["per_condition_agreement"] = per
    (out_dir / "human_agreement.json").write_text(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Held-out grounding evaluation")
    ap.add_argument("--mode", choices=["mock", "live"], default="mock")
    ap.add_argument("--run", default=str(RUN_DEFAULT))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=None, help="first n questions (mock tests)")
    ap.add_argument("--report", action="store_true", help="agreement metrics after annotation")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out_dir = V2 / ("grounding" if a.mode == "live" else "grounding_mock")
    if a.report:
        print(json.dumps(agreement(out_dir), indent=1))
        return
    if "heldout" not in a.run:
        raise SystemExit("grounding is held-out only: the run file name must contain 'heldout'")
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "grounding_claims.jsonl").exists() and not a.force:
        raise SystemExit(f"{out_dir}/grounding_claims.jsonl exists; refusing to rerun (use --force)")
    rows = [json.loads(l) for l in open(a.run) if l.strip()][: a.n]
    qs, corp, idx = data.questions(), data.corpus(), get_index()
    qids = [r["pmid"] for r in rows]
    llm = LLM(mode=a.mode, cache_name="grounding")

    # C1 claim extraction, same prompt and input format as the runtime pipeline
    c1_fail = []

    def ext(r):
        try:
            return r["pmid"], llm.call("c1_extract", SYS_EXTRACT,
                                       f"Explanation: {r['c1']['explanation']}", S_EXTRACT, "extract")["claims"]
        except RuntimeError as e:
            c1_fail.append({"question_id": r["pmid"], "error": str(e)})
            return r["pmid"], []
    with ThreadPoolExecutor(a.workers) as ex:
        c1_claims = dict(ex.map(ext, rows))
    recs = build_claims(rows, c1_claims)
    units = judge_units(recs)
    jobs = [(p, t, s) for (p, t) in units for s in SOURCES]
    print(f"C1 claims {sum(len(v) for v in c1_claims.values())}; unique claims {len(units)}; "
          f"judge calls {len(jobs)} (+{len(rows)} extraction)", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(lambda j: judge_one(llm, qs[j[0]], j[0], j[1], j[2], corp, idx), jobs))
    res = {r["judge_key"]: r for r in results}
    attach_labels(recs, res)

    with open(out_dir / "judge_raw.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / "grounding_claims.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    summ = summarize(recs, qids)
    gold_in_top3 = sum(p in [d["pmid"] for d in idx.search(qs[p], 3)] for p in qids)
    log = llm.log
    by = defaultdict(lambda: {"calls": 0, "cached": 0, "in_tok": 0, "out_tok": 0, "cost_usd": 0.0})
    for l in log:
        b = by[l["stage"]]
        b["calls"] += 1
        b["cached"] += int(l["cached"])
        b["in_tok"] += l["in_tok"] if not l["cached"] else 0
        b["out_tok"] += l["out_tok"] if not l["cached"] else 0
        b["cost_usd"] += l["cost_usd"]
    summ.update({"version": VERSION, "run_file": a.run, "mode": a.mode, "n_questions": len(rows),
                 "evaluator_model": llm.model, "temperature": llm.temperature,
                 "evidence_sources": {"gold": "question's own PubMedQA abstract (CONTEXTS text)",
                                      "retrieved": "top-3 BM25 abstracts, question as query"},
                 "gold_abstract_in_top3": {"count": gold_in_top3, "of": len(rows)},
                 "judge_failures": sum(r["label"] == "judge_failed" for r in results),
                 "judge_flags": dict(Counter(r.get("flag") for r in results if r.get("flag"))),
                 "c1_extraction_failures": c1_fail,
                 "claim_records": {c: {"total": sum(r["condition"] == c for r in recs),
                                       "in_final_answer": sum(r["condition"] == c and r["in_final_answer"] for r in recs)}
                                   for c in CONDS},
                 "usage": llm.summary(),
                 "usage_by_stage": {k: {**v, "cost_usd": round(v["cost_usd"], 6)} for k, v in by.items()}})
    items, key, info = draw_sample(recs)
    summ["annotation_sample"] = info
    (out_dir / "annotation_items.json").write_text(json.dumps(items, indent=1))
    (out_dir / "annotation_key.json").write_text(json.dumps(key, indent=1))
    (out_dir / "grounding_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("gold_abstract_in_top3", "judge_failures", "usage",
                                           "usage_by_stage", "annotation_sample")}, indent=1))


if __name__ == "__main__":
    main()
