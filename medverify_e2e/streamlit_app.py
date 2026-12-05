"""MedVerify demo (V2, frozen pipeline). Run: streamlit run medverify_e2e/streamlit_app.py

Tabs read saved V2 outputs only (held-out results; dev shown separately and labelled as tuned).
The interactive tab can call the frozen pipeline; it uses its own cache ("demo") so it never
touches experiment caches or result files.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from medverify_e2e.llm import LLM
from medverify_e2e import data, evaluate as ev
from medverify_e2e.pipeline import c1
from medverify_e2e.pipeline_v2 import c0_v2, c2_v2

V2 = data.OUT / "v2"
GR = V2 / "grounding"
st.set_page_config(page_title="MedVerify", layout="wide")
st.title("MedVerify")
st.caption("Does checking an LLM answer against retrieved PubMed evidence make it more grounded? "
           "Frozen V2 pipeline · PubMedQA PQA-L · gpt-4.1-mini")

ICON = {"supported": "🟢 supported", "contradicted": "🔴 contradicted", "not_addressed": "⚪ not addressed"}
STATUS_ICON = {"supported": "🟢 supported", "corrected": "🟠 corrected", "removed": "🔴 removed",
               "unverified": "⚪ unverified"}
QS, GOLD = data.questions(), data.gold()
HELD = ev.load_run(ev.V2_HELDOUT) if ev.V2_HELDOUT.exists() else []

with st.sidebar:
    st.header("Settings")
    mode = st.radio("LLM mode (Interactive tab only)", ["live", "mock"],
                    index=0 if os.getenv("OPENAI_API_KEY") else 1,
                    help="Live needs OPENAI_API_KEY. Mock returns placeholder text for UI testing.")
    k = st.slider("BM25 top-k", 1, 10, 3)
    st.caption(f"Held-out run: `{ev.V2_HELDOUT.name}` ({len(HELD)} questions)")


@st.cache_resource
def get_llm(m: str):
    return LLM(mode=m, cache_name="demo")


@st.cache_data
def summary(path: str) -> dict:
    return ev.summarize_run(Path(path))


def usage_line(u):
    return f"{u['calls']} calls · {u['in_tok']} in / {u['out_tok']} out tokens · ${u['cost_usd']:.5f}"


def show_docs(docs, cited=None):
    for d in docs:
        tag = " ← cited" if cited and d["pmid"] == cited else ""
        with st.expander(f"PMID {d['pmid']} (BM25 {d['score']:.1f}){tag}"):
            st.write(d["abstract"])


def show_c2(r2, c0_out):
    st.markdown(f"**Draft (C0):** {c0_out['explanation']}  \n**Decision:** `{r2['initial_decision']}`")
    st.markdown("**Atomic claims → verification → revision**")
    by = {i["claim_id"]: i for i in r2["revision"]}
    for c in r2["claims"]:
        it = by[c["id"]]
        st.markdown(f"**{c['id']}** {c['text']}  \nverifier: {ICON[c['verdict']]} · "
                    f"revision: **{STATUS_ICON[it['status']]}**")
        if c["evidence_flags"]:
            st.warning(f"Evidence record failed validation ({', '.join(c['evidence_flags'])}); "
                       "treated as not addressed.")
        elif c["verdict"] != "not_addressed":
            st.markdown(f"> {c['excerpt']}  \n> PMID {c['pmid']}")
        if it["status"] == "corrected":
            st.markdown(f"Corrected to: *{it['text']}*")
        show_docs(c["retrieved"], c["pmid"])
    for e in r2["enforcement_log"]:
        st.caption(f"Enforcement: {e['claim_id']} · {e['rule']} · {e['detail']}")
    st.markdown(f"**Revised answer**\n\n{r2['revised_explanation']}\n\n**Final decision:** "
                f"`{r2['decision']}`" + (" (changed)" if r2["changed"] else " (unchanged)"))
    st.caption(f"Reviser rationale: {r2['decision_rationale']}")
    st.caption("Verification + revision cost: " + usage_line(r2["usage_c2_only"]))


tab1, tab2, tab3, tab4 = st.tabs(["Interactive Demo", "System Comparison",
                                  "Human Evaluation", "Error Analysis"])

# ------------------------------------------------------------------ Tab 1
with tab1:
    src = st.radio("Question source", ["Held-out PubMedQA question", "Free text"], horizontal=True)
    pm = None
    if src.startswith("Held-out"):
        ids = ev.heldout_ids() if hasattr(ev, "heldout_ids") else [r["pmid"] for r in HELD]
        pm = st.selectbox("Question", ids, format_func=lambda p: f"{p}: {QS[p][:110]}")
        question = QS[pm]
        st.write(question)
    else:
        question = st.text_area("Medical question (yes/no/maybe)", "Does metformin reduce cancer risk?")
        st.caption("Retrieval searches the 1,000-abstract PubMedQA corpus; unrelated topics retrieve "
                   "unrelated evidence.")
    st.caption("Results for held-out questions are already saved. Running here re-calls the model "
               "(live mode) and may differ slightly from the saved run.")
    if st.button("Run C0, C1 and C2", type="primary"):
        try:
            llm = get_llm(mode)
            with st.spinner("Running..."):
                o0 = c0_v2(llm, question)
                st.session_state["demo"] = (question, pm, {"C0": o0, "C1": c1(llm, question, k),
                                                           "C2": c2_v2(llm, question, o0, k)})
        except SystemExit as e:
            st.error(str(e))
    if "demo" in st.session_state:
        question, pm, out = st.session_state["demo"]
        a, b, c = st.columns(3)
        with a:
            st.subheader("C0 · No verification")
            st.markdown(f"{out['C0']['explanation']}  \n**Decision:** `{out['C0']['decision']}`")
            st.caption(usage_line(out["C0"]["usage"]))
        with b:
            st.subheader("C1 · Plain RAG")
            r = out["C1"]
            st.markdown(f"{r['explanation']}  \n**Decision:** `{r['decision']}`  \n"
                        f"**Cited:** {', '.join(r['cited_pmids']) or 'none'}")
            st.caption(usage_line(r["usage"]))
            show_docs(r["retrieved"])
        with c:
            st.subheader("C2 · MedVerify")
            show_c2(out["C2"], out["C0"])
        if pm:
            st.divider()
            st.markdown(f"**PubMedQA gold (evaluation only):** `{GOLD[pm]}` · "
                        + " · ".join(f"{n}: {'✅' if out[n]['decision'] == GOLD[pm] else '❌'} "
                                     f"`{out[n]['decision']}`" for n in out))

# ------------------------------------------------------------------ Tab 2
with tab2:
    if not HELD:
        st.info("No held-out run found.")
    else:
        s = summary(str(ev.V2_HELDOUT))
        st.subheader("Classification (held-out, n=100)")
        st.caption(f"Gold distribution: {s['gold_distribution']}. Held-out is a subset of the same "
                   "PubMedQA dataset, not an independent dataset. Gold labels are used for "
                   "evaluation only.")
        mt = pd.DataFrame(s["metrics"]).T
        st.dataframe(mt.style.format("{:.3f}"))
        st.dataframe(pd.DataFrame(s["predicted_distribution"]).T.fillna(0).astype(int))
        st.caption("Predicted yes/no/maybe per condition.")
        rows = [{"comparison": f"{a} − {b}", "macro-F1 diff": s[key]["diff"], "CI low": s[key]["ci"][0],
                 "CI high": s[key]["ci"][1]}
                for a, b, key in [("C1", "C0", "c1_vs_c0"), ("C2", "C0", "c2_vs_c0"), ("C2", "C1", "c2_vs_c1")]]
        st.dataframe(pd.DataFrame(rows).style.format({"macro-F1 diff": "{:+.3f}", "CI low": "{:+.3f}",
                                                      "CI high": "{:+.3f}"}))
        oh = pd.DataFrame(s["overhead_per_question"]).set_index("condition")
        st.subheader("Overhead per question")
        st.dataframe(oh.style.format({"llm_calls": "{:.1f}", "input_tokens": "{:.0f}",
                                      "output_tokens": "{:.0f}", "cost_usd": "{:.5f}"}))
        st.caption("C2 includes the C0 call. Latency is not reported: cached calls log 0 s.")

        st.subheader("Grounding (independent judge; automated labels, not ground truth)")
        if (GR / "grounding_summary.json").exists():
            g = json.loads((GR / "grounding_summary.json").read_text())
            st.caption(f"Judge: {g['evaluator_model']}, temperature {g['temperature']}, separate prompt "
                       "from the runtime verifier; it never sees PubMedQA labels or runtime verdicts. "
                       f"The gold abstract is in the BM25 top-3 for {g['gold_abstract_in_top3']['count']}"
                       f"/{g['gold_abstract_in_top3']['of']} questions, so the two evidence sources "
                       "overlap heavily.")
            for srcname, title in [("gold", "Gold-abstract evidence"), ("retrieved", "Top-3 BM25 evidence")]:
                st.markdown(f"**{title}**")
                tb = pd.DataFrame({c: {**g["grounding"][srcname][c]["shares"],
                                       "n_claims": g["grounding"][srcname][c]["n_claims"]}
                                   for c in ["C0", "C1", "C2"]}).T
                st.dataframe(tb.style.format({"supported": "{:.1%}", "contradicted": "{:.1%}",
                                              "not_addressed": "{:.1%}", "n_claims": "{:.0f}"}))
            st.caption("C1 answers while reading the same abstracts the judge uses, so its high "
                       "supported share is not a like-for-like comparison with C0 and C2. "
                       "C2 removed claims are excluded from final-answer rates.")
        else:
            st.info("No grounding results found.")
        with st.expander("Development set (tuned over two rounds; not a result)"):
            d = summary(str(ev.V2_DEV))
            st.dataframe(pd.DataFrame(d["metrics"]).T.style.format("{:.3f}"))
        st.dataframe(pd.DataFrame(s["runtime_verifier_stats"]["final_statuses"], index=["claims"]).T)
        st.caption("C2 runtime statuses on held-out. 'unverified' is the runtime verifier's status and "
                   "is kept separate from the independent judge's not_addressed label.")

# ------------------------------------------------------------------ Tab 3
with tab3:
    st.subheader("Human validation of the grounding judge")
    st.markdown("60 unique claims, judged by a human against the **gold abstract only**, with the "
                "judge label and condition hidden. Annotate in the separate interface:")
    st.code("streamlit run medverify_e2e/annotate.py")
    n_items = len(json.loads((GR / "annotation_items.json").read_text())) if (GR / "annotation_items.json").exists() else 0
    csvp = GR / "human_annotations.csv"
    n_done = pd.read_csv(csvp).item_id.nunique() if csvp.exists() else 0
    st.progress(n_done / n_items if n_items else 0.0, text=f"{n_done} / {n_items} annotated")
    if n_items and n_done >= 2:
        from medverify_e2e import grounding
        res = grounding.agreement(GR)
        a, b, c = st.columns(3)
        a.metric("Annotated", res["n_annotated"])
        b.metric("Agreement", f"{res['agreement']:.1%}")
        c.metric("Cohen's kappa", f"{res['cohen_kappa']:.3f}")
        st.dataframe(pd.DataFrame(res["per_class_judge_vs_human"]).T.style.format(
            {"precision": "{:.2f}", "recall": "{:.2f}", "f1": "{:.2f}", "human_support": "{:.0f}"}))
        cm = res["confusion_rows_human_cols_judge"]
        st.dataframe(pd.DataFrame(cm["matrix"], index=[f"human:{x}" for x in cm["labels"]],
                                  columns=[f"judge:{x}" for x in cm["labels"]]))
        if res["n_annotated"] < 60:
            st.caption("Annotation incomplete: numbers are provisional.")
    st.caption("Limitations: the sample is stratified toward rarer labels, so raw agreement is not "
               "prevalence-weighted; 60 claims give wide intervals; only the gold-evidence judge is "
               "validated.")

# ------------------------------------------------------------------ Tab 4
with tab4:
    if not HELD:
        st.info("No held-out run found.")
    else:
        b = ev.error_buckets(HELD)
        st.write({k_: len(v) for k_, v in b.items()})
        st.caption("Heuristic buckets on held-out. Retrieval miss: the question's own abstract is not "
                   "in the claim's top-k. Misleading evidence: the verifier cites another abstract. "
                   "Over-correction: C0 answer correct but C2 wrong. A different abstract can still "
                   "legitimately support a claim; these are not verified error causes.")
        name = st.selectbox("Bucket", list(b))
        items = b[name]
        if items:
            i = st.number_input("Example", 1, len(items), 1) - 1
            r = items[i]["row"]
            st.markdown(f"**Question:** {r['question']}  \n**Gold:** `{GOLD[r['pmid']]}` · "
                        f"C0 `{r['c0']['decision']}` · C1 `{r['c1']['decision']}` · "
                        f"C2 `{r['c2']['decision']}`")
            claims = [items[i]["claim"]] if "claim" in items[i] else r["c2"]["claims"]
            by = {x["claim_id"]: x for x in r["c2"]["revision"]}
            for c in claims:
                st.markdown(f"**{c['id']}** {c['text']}  \nverifier: {ICON[c['verdict']]} "
                            f"(cites {c['pmid'] or 'none'}) · status: {STATUS_ICON[by[c['id']]['status']]}")
                st.caption(c["explanation"])
                show_docs(c["retrieved"], c["pmid"])
            st.markdown(f"**Final C2 answer**\n\n{r['c2']['revised_explanation']}")
