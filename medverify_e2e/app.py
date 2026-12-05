"""MedVerify demo. Run: streamlit run medverify_e2e/app.py"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from medverify_e2e.llm import LLM
from medverify_e2e import data, evaluate as ev
from medverify_e2e.pipeline import c0, c1, c2

st.set_page_config(page_title="MedVerify", layout="wide")
st.title("MedVerify")
st.caption("Does checking an LLM's answer against retrieved PubMed evidence make it more factual?")

VERDICT_ICON = {"supported": "🟢 Supported", "contradicted": "🔴 Contradicted",
                "not_addressed": "⚪ Not addressed"}

QS = data.questions()
GOLD = data.gold()
run_path = ev.latest_run()
ROWS = ev.load_run(run_path) if run_path else []

with st.sidebar:
    st.header("Settings")
    mode = st.radio("LLM mode", ["live", "mock"], index=0 if os.getenv("OPENAI_API_KEY") else 1,
                    help="Live needs OPENAI_API_KEY. Mock returns placeholder text, for UI testing only.")
    k = st.slider("BM25 top-k", 1, 10, 3)
    if run_path:
        st.caption(f"Cached results: `{run_path.name}` ({len(ROWS)} questions)")
        if "mock" in run_path.name:
            st.warning("Cached results come from MOCK mode. Run the live pipeline for real numbers.")
    else:
        st.info("No cached run yet. Run `python -m medverify_e2e.pipeline --mode live --n 200`.")


@st.cache_resource
def get_llm(m: str):
    return LLM(mode=m, cache_name="e2e")


def usage_line(u: dict) -> str:
    return (f"{u['calls']} calls · {u['in_tok']} in / {u['out_tok']} out tokens · "
            f"${u['cost_usd']:.5f} · {u['latency_s']:.1f}s")


def show_docs(docs, highlight=None):
    for d in docs:
        tag = " ← cited" if highlight and d["pmid"] == highlight else ""
        with st.expander(f"PMID {d['pmid']} (BM25 {d['score']:.1f}){tag}"):
            st.write(d["abstract"])


def show_c2(r2: dict, c0_out: dict):
    st.markdown(f"**Initial (C0) answer:** {c0_out['explanation']}  \n**Decision:** `{r2['initial_decision']}`")
    st.markdown("**Atomic claims**")
    for c in r2["claims"]:
        st.markdown(f"**{c['id']}** {c['text']}  \n{VERDICT_ICON[c['verdict']]} · action: `{c['action']}`")
        st.caption(f"Verifier: {c['explanation']}")
        if c["verdict"] != "not_addressed":
            st.markdown(f"> {c['excerpt']}  \n> — PMID {c['pmid']}")
        show_docs(c["retrieved"], c["pmid"])
    counts = pd.Series([c["action"] for c in r2["claims"]]).value_counts().to_dict()
    st.markdown(f"**Revision summary:** {counts}")
    st.markdown(f"**Revised answer:** {r2['revised_explanation']}  \n**Final decision:** `{r2['decision']}`"
                + ("  (changed)" if r2["changed"] else "  (unchanged)"))
    st.caption("Extra cost of verification only: " + usage_line(r2["usage_c2_only"]))


tab1, tab2, tab3, tab4 = st.tabs(["Interactive Demo", "System Comparison",
                                  "Human Evaluation", "Error Analysis"])

# ---------------------------------------------------------------- Tab 1
with tab1:
    src = st.radio("Question source", ["PubMedQA question", "Free text"], horizontal=True)
    pm = None
    if src == "PubMedQA question":
        pm = st.selectbox("Question", list(QS), format_func=lambda p: f"{p}: {QS[p][:110]}")
        question = QS[pm]
        st.write(question)
    else:
        question = st.text_area("Medical question (yes/no/maybe)", "Does metformin reduce cancer risk?")
        st.caption("Retrieval searches the 1,000-abstract PubMedQA corpus, so unrelated topics "
                   "will retrieve unrelated evidence.")
    exp = st.radio("Experiment", ["C0", "C1", "C2", "Compare all"], horizontal=True, index=3)
    if st.button("Run", type="primary"):
        try:
            llm = get_llm(mode)
            want = {"C0": ["C0"], "C1": ["C1"], "C2": ["C0", "C2"],
                    "Compare all": ["C0", "C1", "C2"]}[exp]
            with st.spinner("Running pipeline..."):
                out = {}
                out["C0"] = c0(llm, question)  # C2 reuses this exact object
                if "C1" in want:
                    out["C1"] = c1(llm, question, k)
                if "C2" in want:
                    out["C2"] = c2(llm, question, out["C0"], k)
            st.session_state["demo"] = (question, pm, exp, out)
        except SystemExit as e:
            st.error(str(e))
    if "demo" in st.session_state:
        question, pm, exp, out = st.session_state["demo"]
        shown = ["C0", "C1", "C2"] if exp == "Compare all" else [exp]
        cols = st.columns(len(shown)) if exp == "Compare all" else [st.container()]
        for col, name in zip(cols, shown):
            with col:
                if name == "C0":
                    st.subheader("C0 · No verification")
                    st.markdown(f"{out['C0']['explanation']}  \n**Decision:** `{out['C0']['decision']}`")
                    st.caption(usage_line(out["C0"]["usage"]))
                elif name == "C1":
                    st.subheader("C1 · Plain RAG")
                    r = out["C1"]
                    st.markdown(f"{r['explanation']}  \n**Decision:** `{r['decision']}`  \n"
                                f"**Cited PMIDs:** {', '.join(r['cited_pmids']) or 'none'}")
                    if r["cited_not_retrieved"]:
                        st.error(f"Cited but not retrieved: {r['cited_not_retrieved']}")
                    st.caption(usage_line(r["usage"]))
                    show_docs(r["retrieved"])
                else:
                    st.subheader("C2 · Full MedVerify")
                    show_c2(out["C2"], out["C0"])
        if pm:
            st.divider()
            decs = {n: out[n]["decision"] for n in out}
            st.markdown(f"**PubMedQA gold (evaluation only, shown after the run):** `{GOLD[pm]}` · "
                        + " · ".join(f"{n}: {'✅' if d == GOLD[pm] else '❌'} `{d}`" for n, d in decs.items()))

# ---------------------------------------------------------------- Tab 2
with tab2:
    if not ROWS:
        st.info("No cached run available.")
    else:
        df = ev.decisions(ROWS)
        st.caption(f"Cached results from `{run_path.name}` · n={len(df)} · no models re-run here.")
        m = ev.metrics(df)
        st.subheader("Answer quality (vs PubMedQA gold)")
        mt = pd.DataFrame(m).T
        st.dataframe(mt.style.format("{:.3f}"))
        st.bar_chart(mt)
        st.subheader("Paired bootstrap, macro F1 difference (95% CI)")
        rows_b = []
        for a, b in [("C1", "C0"), ("C2", "C0"), ("C2", "C1")]:
            r = ev.paired_bootstrap(df, a, b)
            rows_b.append({"comparison": f"{a} − {b}", "diff": r["diff"],
                           "CI low": r["ci"][0], "CI high": r["ci"][1],
                           "significant": r["ci"][0] > 0 or r["ci"][1] < 0})
        st.dataframe(pd.DataFrame(rows_b).style.format({"diff": "{:+.3f}", "CI low": "{:+.3f}",
                                                       "CI high": "{:+.3f}"}))
        st.subheader("Revision effects (answer correctness)")
        rv = pd.DataFrame({"C0→C1": ev.revision_effects(df, "C0", "C1"),
                           "C0→C2": ev.revision_effects(df, "C0", "C2")})
        st.dataframe(rv)
        st.bar_chart(rv.loc[["wrong_to_right", "right_to_wrong"]])
        st.subheader("Computational overhead (per question)")
        oh = ev.overhead(ROWS).set_index("condition")
        st.dataframe(oh.style.format({"llm_calls": "{:.1f}", "input_tokens": "{:.0f}",
                                      "output_tokens": "{:.0f}", "cost_usd": "{:.5f}",
                                      "latency_s": "{:.1f}"}))
        c_a, c_b, c_c = st.columns(3)
        c_a.bar_chart(oh["cost_usd"])
        c_b.bar_chart(oh[["input_tokens", "output_tokens"]])
        c_c.bar_chart(oh["latency_s"])
        st.caption("C2 totals include the C0 call it builds on. Latency is the sum of sequential "
                   "calls; cached calls report 0 s, so run with a fresh cache for real latency.")
        st.caption(f"Gold label distribution in this subset: {df.gold.value_counts().to_dict()}")

# ---------------------------------------------------------------- Tab 3
with tab3:
    if not ROWS:
        st.info("No cached run available.")
    else:
        sample = ev.label_sample(ROWS, 60)
        ann = ev.load_annotations()
        done = set(ann.claim_key)
        st.write(f"Annotated **{len(done & {s['claim_key'] for s in sample})} / {len(sample)}** claims. "
                 "The system verdict is hidden until you submit.")
        todo = [s for s in sample if s["claim_key"] not in done]
        if todo:
            s = todo[0]
            c = s["claim"]
            st.markdown(f"**Question:** {s['question']}")
            st.markdown(f"### Claim {c['id']}: {c['text']}")
            st.markdown("Judge the claim **against the abstracts below only**, not real-world truth.")
            show_docs(c["retrieved"])
            label = st.radio("Your label", ev.CLAIM_LABELS, index=None,
                             format_func=lambda x: VERDICT_ICON[x], key=f"l_{s['claim_key']}")
            note = st.text_input("Explanation (optional)", key=f"n_{s['claim_key']}")
            if st.button("Submit", disabled=label is None):
                ev.save_annotation(s["claim_key"], label, note)
                st.rerun()
        else:
            st.success("All claims annotated.")
        ann = ev.load_annotations()
        res = ev.judge_agreement(ann, sample)
        # reveal system verdicts only for claims already annotated
        if res:
            st.subheader("Human vs LLM judge")
            a, b, c3 = st.columns(3)
            a.metric("Annotated", res["n"])
            b.metric("Agreement", f"{res['agreement']:.1%}")
            c3.metric("Cohen's kappa", f"{res['kappa']:.3f}")
            st.dataframe(res["per_class"].style.format({"precision": "{:.2f}", "recall": "{:.2f}",
                                                       "f1": "{:.2f}", "support": "{:.0f}"}))
            st.dataframe(res["confusion"])
            if res["n"] < 30:
                st.caption("Fewer than 30 annotations: treat these numbers as provisional.")
        st.caption(f"Annotations saved to `{ev.ANN_PATH.relative_to(data.ROOT)}`")

# ---------------------------------------------------------------- Tab 4
with tab4:
    if not ROWS:
        st.info("No cached run available.")
    else:
        buckets = ev.error_buckets(ROWS)
        st.write({k: len(v) for k, v in buckets.items()})
        st.caption("Retrieval miss: the claim's source abstract is not in the top-k. Misleading "
                   "evidence: the verifier cites a different abstract than the question's own. "
                   "Over-correction: C0 answer was right, C2 final answer is wrong. These are "
                   "heuristics: a different abstract can still legitimately support a claim.")
        name = st.selectbox("Bucket", list(buckets))
        items = buckets[name]
        if not items:
            st.info("No examples in this bucket.")
        else:
            i = st.number_input("Example", 1, len(items), 1) - 1
            it = items[i]
            r = it["row"]
            st.markdown(f"**Question:** {r['question']}  \n**Gold:** `{GOLD[r['pmid']]}` · "
                        f"C0 `{r['c0']['decision']}` → C2 `{r['c2']['decision']}`")
            st.markdown(f"**Original answer:** {r['c0']['explanation']}")
            claims = [it["claim"]] if "claim" in it else r["c2"]["claims"]
            for c in claims:
                st.markdown(f"**{c['id']}** {c['text']}  \n{VERDICT_ICON[c['verdict']]} "
                            f"(cites {c['pmid'] or 'none'}) · action `{c['action']}`")
                st.caption(c["explanation"])
                show_docs(c["retrieved"], c["pmid"])
            st.markdown(f"**Revised answer:** {r['c2']['revised_explanation']}")
