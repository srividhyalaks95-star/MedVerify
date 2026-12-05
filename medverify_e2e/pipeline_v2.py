"""Experiment V2 pipeline (C0 v2, C1 unchanged, C2 v2 with a new reviser).

V1 code (pipeline.py) and V1 results (results/e2e/v1/) are not modified.
V2 uses its own LLM cache file (data/llm_cache/e2e_v2_<mode>.jsonl) and its own output
files (results/e2e/v2/). C2 still starts from the exact C0 answer of the same run.

NOT RUN YET. Sets: dev = subset(300)[:100], heldout = subset(300)[200:300].
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor

from .llm import LLM

from . import data
from .pipeline import (DEC, S_C0, S_EXTRACT, S_VERIFY, SYS_EXTRACT, SYS_C1, _cost,
                       _obj, _price, _usage, c1, fmt_docs)
from .prompts_v2 import (PROMPT_VERSION, REVISION_STATUSES, SYS_C0_V2, SYS_CORRECTION_CHECK,
                         SYS_REVISE_V2, SYS_VERIFY_V2)
from .retrieve import get_index

V2 = data.OUT / "v2"

S_REVISE_V2 = _obj({
    "claims": {"type": "array", "items": _obj({
        "claim_id": {"type": "string"},
        "status": {"type": "string", "enum": REVISION_STATUSES},
        "text": {"type": "string"},
        "note": {"type": "string"}})},
    "decision": {"type": "string", "enum": DEC},
    "decision_rationale": {"type": "string"}})
S_CORRECTION_CHECK = _obj({"entailed": {"type": "boolean"},
                           "corrects_original": {"type": "boolean"},
                           "reason": {"type": "string"}})


# ------------------------------------------------------------- evidence validation
def _clean(t: str) -> str:
    """Same cleaning the prompt applies to abstracts (see pipeline.fmt_docs)."""
    return "".join(ch for ch in t if ch.isprintable() or ch in "\n ")


def _norm(s: str) -> str:
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def validate_evidence(verdict: str, pmid: str, excerpt: str, docs: list[dict]) -> list[str]:
    """Flags for a verifier evidence record. Only supported/contradicted need evidence.

    pmid_missing | pmid_not_in_retrieved | excerpt_empty | excerpt_not_verbatim
    The excerpt must appear (case/whitespace-insensitive) in the abstract of THAT PMID;
    '...' marks a gap, and each fragment must appear on its own.
    """
    if verdict not in ("supported", "contradicted"):
        return []
    flags = []
    by_pmid = {d["pmid"]: d["abstract"] for d in docs}
    if not pmid:
        flags.append("pmid_missing")
    elif pmid not in by_pmid:
        flags.append("pmid_not_in_retrieved")
    frags = [_norm(f).strip(" .") for f in re.split(r"\.\.\.|\u2026", excerpt or "")]
    frags = [f for f in frags if f]          # drop empty fragments (e.g. excerpt of only '...')
    if not frags:
        flags.append("excerpt_empty")
    elif pmid in by_pmid:
        text = _norm(_clean(by_pmid[pmid]))
        pos = 0
        for f in frags:                       # fragments must appear in the original order
            i = text.find(f, pos)
            if i < 0:
                flags.append("excerpt_not_verbatim")
                break
            pos = i + len(f)
    return flags


def c0_v2(llm: LLM, question: str) -> dict:
    o = llm.call("c0_answer_v2", SYS_C0_V2,
                 f"Question: {question}", S_C0, "c0")
    return {"explanation": o["explanation"], "decision": o["decision"],
            "usage": _cost(_usage([o]), *_price()), "prompt_version": PROMPT_VERSION}


def extract_and_verify(llm: LLM, c0_out: dict, k: int = 3) -> tuple[list[dict], list[dict]]:
    """Claim extraction + per-claim verification (prompts identical to V1)."""
    outs = []
    ex = llm.call("c2_extract", SYS_EXTRACT, f"Explanation: {c0_out['explanation']}",
                  S_EXTRACT, "extract")
    outs.append(ex)
    claims = []
    for i, text in enumerate(ex["claims"], 1):
        docs = get_index().search(text, k)
        try:
            v = llm.call("c2_verify_v2", SYS_VERIFY_V2,
                         f"Claim: {text}\n\nAbstracts:\n{fmt_docs(docs)}", S_VERIFY, "verify")
            failed = False
        except RuntimeError:
            v = {"verdict": "not_addressed", "pmid": "", "excerpt": "",
                 "explanation": "Verifier failed (invalid JSON); treated as not addressed.",
                 "_usage": {"in_tok": 0, "out_tok": 0, "latency_s": 0.0, "cached": False}}
            failed = True
        outs.append(v)
        shown = {d["pmid"] for d in docs}
        flags = validate_evidence(v["verdict"], v["pmid"], v["excerpt"], docs)
        needs_ev = v["verdict"] in ("supported", "contradicted")
        claims.append({"id": f"A{i}", "text": text, "retrieved": docs,
                       "verdict": v["verdict"], "pmid": v["pmid"], "excerpt": v["excerpt"],
                       "explanation": v["explanation"], "verify_failed": failed,
                       "pmid_in_retrieved": (v["pmid"] in shown) if v["pmid"] else None,
                       # raw verdict above is kept; an invalid evidence record is flagged and the
                       # claim is treated as not_addressed downstream (never silently accepted)
                       "evidence_flags": flags,
                       "evidence_valid": (not flags) if needs_ev else None,
                       "effective_verdict": "not_addressed" if flags else v["verdict"]})
    return claims, outs


def reviser_input(question: str, c0_out: dict, claims: list[dict]) -> str:
    """The reviser sees effective verdicts plus PMID and verbatim excerpt for valid evidence."""
    blocks = []
    for c in claims:
        v = c["effective_verdict"]
        b = f"{c['id']}: {c['text']}\n  verdict: {v}"
        if v in ("supported", "contradicted"):
            b += f"\n  PMID: {c['pmid']}\n  excerpt: \"{c['excerpt']}\""
        if c["evidence_flags"]:
            note = ("the verifier's evidence record failed validation "
                    f"({', '.join(c['evidence_flags'])}); treated as not addressed")
        else:
            note = c["explanation"]
        blocks.append(b + f"\n  verifier note: {note}")
    return (f"Question: {question}\n\nDraft answer: {c0_out['explanation']}\n"
            f"Draft decision: {c0_out['decision']}\n\nClaims:\n" + "\n\n".join(blocks))


def _log(claim_id, rule, model_status, enforced, detail=""):
    return {"claim_id": claim_id, "rule": rule, "model_status": model_status,
            "enforced_status": enforced, "detail": detail}


def enforce(claims: list[dict], model_items: list[dict], entail=None) -> tuple[list[dict], list[dict]]:
    """Apply the revision rules in code, so a model slip cannot break them. Every override is logged.

    effective supported     -> 'supported', PMID/excerpt = the verifier's for THAT claim
    effective not_addressed -> 'unverified', text unchanged, NO PMID
    effective contradicted  -> 'removed', or 'corrected' only if ALL hold:
        non-empty replacement; every number in it appears in the excerpt; and
        entail(replacement, excerpt) says the excerpt directly states it.
        Otherwise 'removed' with no replacement.
    Returns (final items, enforcement log).
    """
    by_id = {m["claim_id"]: m for m in model_items}
    log = [_log(m["claim_id"], "unknown_claim_id", m["status"], None)
           for m in model_items if m["claim_id"] not in {c["id"] for c in claims}]
    out = []
    for c in claims:
        m = by_id.get(c["id"])
        want = m["status"] if m else None
        text = m["text"].strip() if m else ""
        note = m["note"] if m else ""
        v = c["effective_verdict"]
        if m is None:
            log.append(_log(c["id"], "missing_model_item", None, None))
        if v == "supported":
            if want != "supported":
                log.append(_log(c["id"], "supported_claim_status_changed", want, "supported"))
            item = {"status": "supported", "text": c["text"], "pmid": c["pmid"],
                    "excerpt": c["excerpt"]}
        elif v == "not_addressed":
            if want != "unverified":
                log.append(_log(c["id"], "unaddressed_claim_status_changed", want, "unverified"))
            item = {"status": "unverified", "text": c["text"], "pmid": "", "excerpt": ""}
        else:  # contradicted, evidence record already validated
            item = {"status": "removed", "text": "", "pmid": c["pmid"], "excerpt": c["excerpt"]}
            if want == "corrected":
                why = None
                if not text:
                    why = "empty replacement"
                else:
                    nums = re.findall(r"\d+(?:\.\d+)?", text)
                    ex = _norm(c["excerpt"])
                    missing = [n for n in nums if n not in ex]
                    if missing:
                        why = f"numbers not in excerpt: {missing}"   # pre-filter: can only reject
                    elif entail is None:
                        why = "entailment checker unavailable"
                    else:
                        try:
                            ok, reason = entail(c["text"], text, c["excerpt"])
                        except Exception as e:   # checker error or invalid response
                            ok, reason = False, f"checker error: {type(e).__name__}: {e}"
                        if ok is not True:
                            why = f"correction not accepted by checker: {reason}"
                if why:
                    log.append(_log(c["id"], "correction_rejected", want, "removed", why))
                else:
                    item = {"status": "corrected", "text": text, "pmid": c["pmid"],
                            "excerpt": c["excerpt"]}
            elif want != "removed":
                log.append(_log(c["id"], "contradicted_claim_status_changed", want, "removed"))
        item.update({"claim_id": c["id"], "original_text": c["text"], "note": note,
                     "verdict": c["verdict"], "effective_verdict": v})
        out.append(item)
    return out, log


def render_answer(items: list[dict]) -> str:
    """Deterministic final text that keeps supported / corrected / unverified / removed apart."""
    def sec(title, lines):
        return f"{title}\n" + "\n".join(lines) if lines else ""
    sup = [f"- {i['text']} [PMID {i['pmid']}]" for i in items if i["status"] == "supported"]
    cor = [f"- {i['text']} [PMID {i['pmid']}] (corrects: \"{i['original_text']}\")"
           for i in items if i["status"] == "corrected"]
    unv = [f"- {i['text']}" for i in items if i["status"] == "unverified"]
    rem = [f"- \"{i['original_text']}\" (contradicted by PMID {i['pmid']}; "
           f"no supported replacement)" for i in items if i["status"] == "removed"]
    parts = [sec("Supported by retrieved evidence:", sup),
             sec("Corrected according to retrieved evidence:", cor),
             sec("Unverified (retrieved evidence does not address these; not shown to be true "
                 "or false):", unv),
             sec("Removed (contradicted by retrieved evidence):", rem)]
    return "\n\n".join(p for p in parts if p)


def make_entail(llm: LLM, outs: list[dict]):
    """Narrow LLM check: does the single excerpt directly state the replacement claim?
    Only called for correction proposals that already passed the numeric check."""
    def entail(original: str, replacement: str, excerpt: str) -> tuple[bool, str]:
        o = llm.call("c2_correction_check", SYS_CORRECTION_CHECK,
                     f"Original (contradicted) claim: {original}\n\n"
                     f"Proposed corrected claim: {replacement}\n\nEvidence excerpt: {excerpt}",
                     S_CORRECTION_CHECK, "corr_check")
        outs.append(o)
        e, c = o.get("entailed"), o.get("corrects_original")
        if not isinstance(e, bool) or not isinstance(c, bool):
            raise ValueError(f"invalid checker response: entailed={e!r}, corrects_original={c!r}")
        return (e and c), str(o.get("reason", ""))
    return entail


def revise_v2(llm: LLM, question: str, c0_out: dict, claims: list[dict],
              outs: list[dict]) -> dict:
    rv = llm.call("c2_revise_v2", SYS_REVISE_V2, reviser_input(question, c0_out, claims),
                  S_REVISE_V2, "revise")
    outs.append(rv)
    items, log = enforce(claims, rv["claims"], make_entail(llm, outs))
    raw = {k: v for k, v in rv.items() if k != "_usage"}   # raw model response, retained
    return {"items": items, "revised_explanation": render_answer(items),
            "decision": rv["decision"], "decision_rationale": rv["decision_rationale"],
            "raw_reviser_response": raw, "enforcement_log": log}


def c2_v2(llm: LLM, question: str, c0_out: dict, k: int = 3) -> dict:
    """c0_out is the exact C0 v2 output; it is reused, never regenerated."""
    claims, outs = extract_and_verify(llm, c0_out, k)
    rev = revise_v2(llm, question, c0_out, claims, outs)
    acts = {i["claim_id"]: i["status"] for i in rev["items"]}
    for c in claims:
        c["action"] = acts.get(c["id"], "unverified")
    return {"claims": claims, "revision": rev["items"],
            "revised_explanation": rev["revised_explanation"],
            "decision": rev["decision"], "decision_rationale": rev["decision_rationale"],
            "raw_reviser_response": rev["raw_reviser_response"],
            "enforcement_log": rev["enforcement_log"],
            "initial_decision": c0_out["decision"],
            "changed": rev["decision"] != c0_out["decision"],
            "usage_c2_only": _cost(_usage(outs), *_price()), "prompt_version": PROMPT_VERSION}


def run_question_v2(llm: LLM, pmid: str, question: str, k: int = 3) -> dict:
    r0 = c0_v2(llm, question)
    r1 = c1(llm, question, k)          # C1 prompt and retrieval unchanged from V1
    r2 = c2_v2(llm, question, r0, k)
    u2 = dict(r2["usage_c2_only"])
    for f in ("calls", "in_tok", "out_tok", "cost_usd", "latency_s"):
        u2[f] = u2[f] + r0["usage"][f]
    r2["usage"] = u2
    return {"pmid": pmid, "question": question, "k": k, "prompt_version": PROMPT_VERSION,
            "c0": r0, "c1": r1, "c2": r2}


def question_ids(which: str) -> list[str]:
    ids = data.subset(300)
    return {"dev": ids[:100], "heldout": ids[200:300]}[which]


def write_config(which: str, k: int, mode: str):
    V2.mkdir(parents=True, exist_ok=True)
    from .config import LLM_MODEL
    cfg = {"prompt_version": PROMPT_VERSION, "model": LLM_MODEL, "temperature": 0.0, "k": k,
           "retrieval": "BM25 (rank_bm25 BM25Okapi) over PubMedQA PQA-L CONTEXTS only",
           "set": which, "n_questions": len(question_ids(which)), "mode": mode,
           "subset_seed": 0, "cache": f"data/llm_cache/e2e_v2_{mode}.jsonl",
           "prompts": {"c0_v2": SYS_C0_V2, "c1_unchanged_from_v1": SYS_C1,
                       "extract_unchanged_from_v1": SYS_EXTRACT,
                       "verify_v2_strict_excerpts": SYS_VERIFY_V2, "reviser_v2": SYS_REVISE_V2,
                       "correction_check": SYS_CORRECTION_CHECK},
           "schemas": {"reviser": S_REVISE_V2, "correction_check": S_CORRECTION_CHECK},
           "evidence_validation": "excerpt must be verbatim in the abstract of the cited PMID; "
                                  "invalid records are flagged and treated as not_addressed",
           "correction_rule": "contradicted claim becomes 'corrected' only if replacement is "
                              "non-empty, every number is in the excerpt, and the entailment check "
                              "passes; otherwise removed with no replacement"}
    (V2 / f"config_{which}_{mode}.json").write_text(json.dumps(cfg, indent=1))


def main():
    ap = argparse.ArgumentParser(description="Experiment V2 (not run automatically).")
    ap.add_argument("--set", choices=["dev", "heldout"], required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--mode", choices=["mock", "live"], default="mock")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=None, help="use only the first n questions (smoke tests)")
    ap.add_argument("--confirm_frozen", action="store_true",
                    help="required for --set heldout: confirms prompts are frozen")
    a = ap.parse_args()
    if a.set == "heldout" and not a.confirm_frozen:
        raise SystemExit("heldout requires --confirm_frozen (prompts must be frozen first)")
    llm = LLM(mode=a.mode, cache_name="e2e_v2")
    qs = data.questions()
    ids = question_ids(a.set)[: a.n]
    write_config(a.set, a.k, a.mode)
    tag = f"_n{a.n}" if a.n else ""
    path = V2 / f"run_{a.set}{tag}_{a.mode}_k{a.k}.jsonl"
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda p: run_question_v2(llm, p, qs[p], a.k), ids))
    with open(path, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    cl = [c for r in res for c in r["c2"]["claims"]]
    nfail = sum(c.get("verify_failed", False) for c in cl)
    nbad = sum(bool(c["evidence_flags"]) for c in cl)
    logs = [e for r in res for e in r["c2"]["enforcement_log"]]
    print(f"wrote {path} ({len(res)} questions, {len(cl)} claims)")
    print(f"verifier failures: {nfail}; invalid evidence records: {nbad}; "
          f"enforcement overrides: {len(logs)}")
    print(json.dumps(llm.summary(), indent=1))


if __name__ == "__main__":
    main()
