"""C0 / C1 / C2 pipelines for PubMedQA yes/no/maybe questions.

C0  no verification: LLM answers from the question alone.
C1  plain RAG: LLM answers with the top-k BM25 abstracts for the question.
C2  MedVerify: takes the EXACT C0 output (not regenerated), extracts atomic claims,
    retrieves BM25 evidence per claim, verifies each claim, then revises the answer.

Gold labels are never passed to any function here.
Every call's tokens, cost and latency are recorded in `usage`.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from .llm import LLM

from . import data
from .retrieve import get_index

DEC = ["yes", "no", "maybe"]
VERDICTS = ["supported", "contradicted", "not_addressed"]
REVISIONS = ["retained", "corrected", "removed", "qualified"]


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}


S_C0 = _obj({"explanation": {"type": "string"}, "decision": {"type": "string", "enum": DEC}})
S_C1 = _obj({"explanation": {"type": "string"}, "decision": {"type": "string", "enum": DEC},
             "cited_pmids": {"type": "array", "items": {"type": "string"}}})
S_EXTRACT = _obj({"claims": {"type": "array", "items": {"type": "string"}}})
S_VERIFY = _obj({"verdict": {"type": "string", "enum": VERDICTS},
                 "pmid": {"type": "string"}, "excerpt": {"type": "string"},
                 "explanation": {"type": "string"}})
S_REVISE = _obj({"revised_explanation": {"type": "string"},
                 "decision": {"type": "string", "enum": DEC},
                 "claim_actions": {"type": "array", "items": _obj({
                     "claim_id": {"type": "string"},
                     "action": {"type": "string", "enum": REVISIONS}})}})

SYS_C0 = ("You are a biomedical expert. Answer the yes/no/maybe research question from your own "
          "knowledge. Give a short explanation (2-4 sentences, concrete facts) and a decision: "
          "yes, no, or maybe (use maybe when the evidence is mixed or inconclusive).")
SYS_C1 = ("You are a biomedical expert. Answer the yes/no/maybe research question using the "
          "provided PubMed abstracts. Give a short explanation (2-4 sentences) and a decision: "
          "yes, no, or maybe (mixed or inconclusive evidence). List the PMIDs you relied on in "
          "cited_pmids; only use PMIDs shown.")
SYS_EXTRACT = ("Split the explanation into atomic factual claims: each is one self-contained, "
               "checkable statement (no pronouns, no compound claims). Do not add facts that are "
               "not in the text. Return 1-6 claims.")
SYS_VERIFY = ("You verify ONE medical claim against the provided PubMed abstracts only (ignore "
              "your own knowledge). Verdict: 'supported' if an abstract states or clearly implies "
              "it; 'contradicted' if an abstract states the opposite; 'not_addressed' if no "
              "abstract speaks to it. Do not call a claim contradicted just because it is "
              "missing. For supported/contradicted give the PMID and a short verbatim excerpt "
              "from that abstract (at most 40 words); otherwise return empty strings for pmid and "
              "excerpt. Add a one-sentence explanation (at most 30 words). Keep the whole answer "
              "short.")
SYS_REVISE = ("Revise the draft answer using the claim verdicts. Keep supported claims; correct "
              "contradicted claims to match the evidence; remove or qualify (hedge) claims that "
              "are not addressed. Then give the final decision yes/no/maybe. For every claim "
              "give an action: retained, corrected, removed or qualified. Do not introduce new "
              "facts beyond the verified evidence.")


def fmt_docs(docs: list[dict]) -> str:
    def clean(t: str) -> str:
        # drop control / non-printable characters that can derail JSON generation
        return "".join(ch for ch in t if ch.isprintable() or ch in "\n ")
    return "\n\n".join(f"[PMID {d['pmid']}]\n{clean(d['abstract'])}" for d in docs)


def _usage(llm_outputs: list[dict]) -> dict:
    us = [o["_usage"] for o in llm_outputs]
    return {"calls": len(us), "in_tok": sum(u["in_tok"] for u in us),
            "out_tok": sum(u["out_tok"] for u in us),
            "cost_usd": 0.0, "latency_s": sum(u["latency_s"] for u in us),
            "cached_calls": sum(u["cached"] for u in us)}


def _cost(u: dict, llm_in: float, llm_out: float) -> dict:
    u["cost_usd"] = (u["in_tok"] * llm_in + u["out_tok"] * llm_out) / 1e6
    return u


def _price():
    from .llm import PRICE_IN, PRICE_OUT
    return PRICE_IN, PRICE_OUT


def c0(llm: LLM, question: str) -> dict:
    o = llm.call("c0_answer", SYS_C0, f"Question: {question}", S_C0, "c0")
    return {"explanation": o["explanation"], "decision": o["decision"],
            "usage": _cost(_usage([o]), *_price())}


def c1(llm: LLM, question: str, k: int = 3) -> dict:
    docs = get_index().search(question, k)
    o = llm.call("c1_rag", SYS_C1, f"Question: {question}\n\nAbstracts:\n{fmt_docs(docs)}",
                 S_C1, "c1")
    shown = {d["pmid"] for d in docs}
    return {"retrieved": docs, "explanation": o["explanation"], "decision": o["decision"],
            "cited_pmids": o["cited_pmids"],
            "cited_not_retrieved": [p for p in o["cited_pmids"] if p not in shown],
            "usage": _cost(_usage([o]), *_price())}


def c2(llm: LLM, question: str, c0_out: dict, k: int = 3) -> dict:
    """c0_out is the exact C0 result (explanation + decision); it is reused, never regenerated."""
    outs = []
    ex = llm.call("c2_extract", SYS_EXTRACT, f"Explanation: {c0_out['explanation']}",
                  S_EXTRACT, "extract")
    outs.append(ex)
    claims = []
    for i, text in enumerate(ex["claims"], 1):
        docs = get_index().search(text, k)
        try:
            v = llm.call("c2_verify", SYS_VERIFY,
                         f"Claim: {text}\n\nAbstracts:\n{fmt_docs(docs)}", S_VERIFY, "verify")
            failed = False
        except RuntimeError:
            # model kept returning invalid JSON: record as not addressed and flag it
            v = {"verdict": "not_addressed", "pmid": "", "excerpt": "",
                 "explanation": "Verifier failed (invalid JSON); treated as not addressed.",
                 "_usage": {"in_tok": 0, "out_tok": 0, "latency_s": 0.0, "cached": False}}
            failed = True
        outs.append(v)
        shown = {d["pmid"] for d in docs}
        claims.append({"id": f"A{i}", "text": text, "retrieved": docs,
                       "verdict": v["verdict"], "pmid": v["pmid"], "excerpt": v["excerpt"],
                       "explanation": v["explanation"], "verify_failed": failed,
                       "pmid_in_retrieved": (v["pmid"] in shown) if v["pmid"] else None})
    summary = "\n".join(f"{c['id']}: {c['text']} -> {c['verdict']} ({c['explanation']})"
                        for c in claims)
    rv = llm.call("c2_revise", SYS_REVISE,
                  f"Question: {question}\n\nDraft explanation: {c0_out['explanation']}\n"
                  f"Draft decision: {c0_out['decision']}\n\nClaim verdicts:\n{summary}",
                  S_REVISE, "revise")
    outs.append(rv)
    acts = {a["claim_id"]: a["action"] for a in rv["claim_actions"]}
    for c in claims:
        c["action"] = acts.get(c["id"], "retained")
    return {"claims": claims, "revised_explanation": rv["revised_explanation"],
            "decision": rv["decision"], "initial_decision": c0_out["decision"],
            "changed": rv["decision"] != c0_out["decision"],
            "usage_c2_only": _cost(_usage(outs), *_price())}


def run_question(llm: LLM, pmid: str, question: str, k: int = 3) -> dict:
    """All three conditions for one question; C2 reuses the C0 result."""
    r0 = c0(llm, question)
    r1 = c1(llm, question, k)
    r2 = c2(llm, question, r0, k)
    u2 = dict(r2["usage_c2_only"])
    # C2 total cost includes the C0 call it builds on
    for f in ("calls", "in_tok", "out_tok", "cost_usd", "latency_s"):
        u2[f] = u2[f] + r0["usage"][f]
    r2["usage"] = u2
    return {"pmid": pmid, "question": question, "k": k, "c0": r0, "c1": r1, "c2": r2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--mode", choices=["mock", "live"], default="mock")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    llm = LLM(mode=a.mode, cache_name="e2e")
    qs = data.questions()
    ids = data.subset(a.n)
    data.OUT.mkdir(parents=True, exist_ok=True)
    path = data.OUT / f"run_{a.mode}_n{a.n}_k{a.k}.jsonl"
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda p: run_question(llm, p, qs[p], a.k), ids))
    with open(path, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {path} ({len(res)} questions)")
    nfail = sum(c.get("verify_failed", False) for r in res for c in r["c2"]["claims"])
    ntot = sum(len(r["c2"]["claims"]) for r in res)
    print(f"verifier failures (treated as not_addressed): {nfail} / {ntot} claims")
    print(json.dumps(llm.summary(), indent=1))


if __name__ == "__main__":
    main()
