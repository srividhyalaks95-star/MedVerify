# MedVerify: video script (target 6:30)

Numbers are from the held-out run (n=100) and the grounding run. Judge labels are automated, not ground truth.
Fill the human-validation numbers in segment 8 after annotation.

**1. Motivation (0:00-0:45)**
- LLMs answer medical questions fluently, but some claims are wrong or unsupported by the literature.
- RAG gives the model evidence, but nobody checks the answer against it.
- Our question: does verifying and revising an answer claim by claim make it better grounded, and what does it cost?
- Dataset: PubMedQA, 1,000 yes/no/maybe questions with abstracts. Model: gpt-4.1-mini.

**2. Architecture (0:45-1:45)** *(show the pipeline diagram)*
- Three systems. C0: the model answers alone. C1: plain RAG, top-3 BM25 abstracts. C2: MedVerify, which starts from the exact C0 answer.
- C2 stages: extract claims, retrieve per claim, verify, validate evidence, revise, enforce.
- Key design rule: "not addressed" is not "false".

**3. Atomic claims (1:45-2:15)** *(demo: Interactive tab, one held-out question)*
- The draft is split into 1-6 self-contained claims, one checkable fact each.

**4. BM25 retrieval (2:15-2:45)**
- Each claim is a BM25 query over the 1,000-abstract corpus; top-3 abstracts returned.
- Note: small favourable corpus. The question's own abstract is in the top 3 for 98 of 100 questions.

**5. Verification, validation, revision (2:45-4:00)** *(demo: show a corrected claim and an unverified claim)*
- Verifier returns supported / contradicted / not addressed with a PMID and a verbatim excerpt.
- Code checks the excerpt is really in the cited abstract. 11 of 376 records failed on held-out.
- Reviser: supported kept; contradicted corrected or removed; not addressed kept as "unverified".
- Corrections only if a separate checker confirms the one excerpt states the whole replacement and corrects the original. Every override is logged.

**6. C0 / C1 / C2 classification (4:00-4:50)** *(System Comparison tab)*
- Held-out accuracy: C0 0.47, C1 0.78, C2 0.57. Macro-F1: 0.381, 0.631, 0.519.
- C2 improves on its draft (+0.138 macro-F1, CI 0.037 to 0.240) but stays below plain RAG. C2 vs C1: -0.112, CI includes zero.
- Both C0 and C2 over-use "maybe" (25 and 32 predictions vs 17 gold). I did not tune this further.
- Cost: C1 about $0.0006 per question; C2 about $0.0054 and 9 calls.

**7. Grounding (4:50-5:50)**
- Independent judge, separate prompt, never sees gold labels or runtime verdicts. Two evidence sources, same for all systems.
- Against the gold abstract: contradicted claims fall from 4.4% (C0) to 1.7% (C2); answers with a contradicted claim 19 to 8.
- Supported share moves only +3.1 points, and not-addressed stays about 39%, because unverified claims are kept.
- C1 has the highest supported share, but it reads the same evidence the judge uses, so it is not a like-for-like comparison.
- About a quarter of runtime-unverified claims were actually supported: retrieval or quoting missed support.

**8. Human validation (5:50-6:10)**
- 60 claims, judge label hidden. Agreement 75%, Cohen's kappa 0.62; per-class results in the paper.
- The judge is lenient: it called 7 of 19 human "not addressed" claims supported, so supported shares are probably overestimated.
- Agreement is lower on C0 and C2 claims (about 63-65%) than on C1 claims (95%). One annotator; only the gold-evidence judge is validated.

**9. Limitations and conclusion (6:10-6:30)**
- Same-dataset held-out subset; favourable corpus; judge is the same model family; "maybe" over-use; one run, wide intervals.
- Takeaway: verification reduced contradicted claims and separated verified from unverified content, but did not beat plain RAG here.
