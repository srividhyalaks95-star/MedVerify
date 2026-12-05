# MedVerify: Claim-Level Verification and Revision of LLM Answers to Biomedical Questions

MedVerify checks an LLM's answer to a biomedical question claim by claim against retrieved PubMed abstracts, then revises the answer. The central design rule is that **"not addressed" is not "false"**: claims the evidence does not cover are kept and marked *unverified*, not deleted or rewritten.

Track: *Inference and Grounding: Factuality and Verification* (individual project).

**Video walkthrough:** [Watch on YouTube](https://youtu.be/erqQ0LTJCao?si=iyEdWNHg95g4tH8L)

![MedVerify pipeline](docs/pipeline.png)

## Systems compared

| System | Description |
|---|---|
| **C0** | The model answers from its own knowledge (explanation + yes/no/maybe). |
| **C1** | Plain RAG: top-3 BM25 abstracts are given to the model. |
| **C2 (MedVerify)** | Starts from the exact C0 answer and applies the six stages below. |

### MedVerify stages
1. **Claim extraction**: the C0 explanation is split into 1–6 atomic claims.
2. **Retrieval**: each claim is a BM25 query; top-3 abstracts are returned.
3. **Verification**: supported / contradicted / not addressed, with a PMID and a verbatim quote.
4. **Evidence validation**: in code, the quote must appear in the cited retrieved abstract.
5. **Revision**: each claim is kept, corrected, removed, or marked unverified; the decision is reassessed.
6. **Enforcement**: corrections are checked in code and by a separate checker; every override is logged.

## Setup

Python 3.13 is used.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=...   # needed only for new live calls
```

## Usage

```bash
# Interactive demo and result viewer (4 tabs)
streamlit run medverify_e2e/streamlit_app.py      # http://localhost:8501

# Summarize a run file
python -m medverify_e2e.evaluate --run results/e2e/v2/run_heldout_live_k3.jsonl

# Offline tests (no API key needed)
python -m medverify_e2e.test_v2_offline
```

## Data and protocol

- Dataset: PubMedQA PQA-L (1,000 expert-labelled questions). The evidence corpus is the abstract text of these 1,000 questions; no labels are shown to any model.
- Development set: positions 1–100 (prompt tuning, not a result). Held-out set: positions 201–300 (run once after freezing prompts and code).
- Model: `gpt-4.1-mini`, temperature 0, structured JSON outputs, k = 3.

## Held-out results (n = 100)

| System | Accuracy | Macro-F1 | Calls / question | Cost / question |
|---|---|---|---|---|
| C0 | 0.47 | 0.381 | 1.0 | $0.0002 |
| C1 | 0.78 | 0.631 | 1.0 | $0.0006 |
| C2 | 0.57 | 0.519 | 9.1 | $0.0054 |

Grounding, judged by an independent LLM judge against the gold abstract (automated labels, not ground truth):

| System | Supported | Contradicted | Not addressed |
|---|---|---|---|
| C0 | 56.4% | 4.4% | 39.2% |
| C1 | 80.3% | 10.2% | 9.5% |
| C2 | 59.5% | 1.7% | 38.8% |

- Verification lowers contradicted claims relative to the draft and improves decision accuracy over it, but does not match plain RAG on accuracy, at about 8.5× its cost.
- C1 reads the same evidence the judge uses, so its grounding scores are not like-for-like.
- Judge vs. one human annotator on 60 claims: 75% agreement, Cohen's κ = 0.62. The judge is lenient, so supported shares are probably overestimated.

## Repository layout

```
medverify_e2e/     pipeline (pipeline.py, pipeline_v2.py, prompts_v2.py), retrieval, grounding judge,
                   evaluation, Streamlit apps, offline tests
results/e2e/       V1 results (v1/) and frozen V2 runs, summaries and grounding outputs (v2/)
data/llm_cache/    cached LLM responses
docs/              figures used in this README
```

## Limitations

The held-out set is a subset of the same dataset and the corpus is small and favourable to retrieval. The judge, generator and verifier are the same model. Human validation covers 60 claims from one annotator. Results come from one run at temperature 0.

## Note on naming

Another paper, Lakshmi et al. (ICUIS 2026), uses the name MedVerify for a different, fine-tuned-model framework. This project is independent of it.
