"""Human annotation interface for the grounding validation sample.

Run:  .venv/bin/streamlit run medverify_e2e/annotate.py
Shows the question, ONE claim and the gold abstract. The judge's label, the condition and any
system output are NOT shown. Labels are written to results/e2e/v2/grounding/human_annotations.csv
(`annotation_items.json` holds only what is displayed; the judge labels are in a separate key file).
Set MEDVERIFY_GROUNDING_DIR=grounding_mock to try it on mock output.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "results" / "e2e" / "v2" / os.getenv("MEDVERIFY_GROUNDING_DIR", "grounding")
LABELS = ["supported", "contradicted", "not_addressed"]
HELP = {"supported": "Everything the claim says is stated in the abstract or follows directly from it.",
        "contradicted": "The abstract states something that conflicts with the claim.",
        "not_addressed": "The abstract does not settle the claim (missing information is not a contradiction)."}
CSV = DIR / "human_annotations.csv"


def load_ann() -> pd.DataFrame:
    if CSV.exists():
        return pd.read_csv(CSV)
    return pd.DataFrame(columns=["item_id", "human_label", "note", "timestamp"])


def save(item_id, label, note):
    df = load_ann()
    df = df[df.item_id != item_id]
    df = pd.concat([df, pd.DataFrame([{"item_id": item_id, "human_label": label, "note": note,
                                       "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}])])
    df.to_csv(CSV, index=False)


st.set_page_config(page_title="Grounding annotation", layout="wide")
st.title("Claim annotation")
if not (DIR / "annotation_items.json").exists():
    st.error(f"No sample found in {DIR}. Run the grounding evaluation first.")
    st.stop()
items = json.loads((DIR / "annotation_items.json").read_text())
ann = load_ann()
done = dict(zip(ann.item_id, ann.human_label))
st.session_state.setdefault("i", next((k for k, it in enumerate(items) if it["item_id"] not in done), 0))
i = min(max(st.session_state["i"], 0), len(items) - 1)
it = items[i]

st.progress(len(done) / len(items), text=f"{len(done)} of {len(items)} annotated")
st.caption("Judge only against the abstract below, not your own knowledge. "
           "Model predictions and system names are hidden.")
st.subheader(f"Item {i + 1} / {len(items)}")
st.markdown(f"**Question:** {it['question']}")
st.info(f"**Claim:** {it['claim']}")
with st.expander("Evidence abstract", expanded=True):
    st.write(it["abstract"])
cur = done.get(it["item_id"])
choice = st.radio("Is the claim supported by this abstract?", LABELS,
                  index=LABELS.index(cur) if cur in LABELS else None,
                  format_func=lambda l: f"{l}: {HELP[l]}", key=f"r{i}")
note = st.text_input("Note (optional)", key=f"n{i}")
c1, c2, c3 = st.columns(3)
if c1.button("Previous", disabled=i == 0):
    st.session_state["i"] = i - 1
    st.rerun()
if c2.button("Save and next", type="primary", disabled=choice is None):
    save(it["item_id"], choice, note)
    st.session_state["i"] = min(i + 1, len(items) - 1)
    st.rerun()
if c3.button("Skip", disabled=i == len(items) - 1):
    st.session_state["i"] = i + 1
    st.rerun()
if len(done) == len(items):
    st.success("All items annotated. Run: python -m medverify_e2e.grounding --report")
