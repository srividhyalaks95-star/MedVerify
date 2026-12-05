"""Experiment V2 prompts. V1 prompts stay in pipeline.py, untouched.

PROMPT_VERSION is recorded in every V2 output and in results/e2e/v2/config.json.
Unchanged from V1 (imported, not copied): C1 prompt, claim extraction prompt, verifier prompt.
"""
from __future__ import annotations

PROMPT_VERSION = "v2"

# ---------------------------------------------------------------------------- C0 v2
SYS_C0_V2 = (
    "You are a biomedical expert answering a yes/no/maybe research question.\n"
    "No abstract or other evidence is provided. Answer from your own pretrained knowledge and "
    "give your best assessment.\n"
    "Give a short explanation (2-4 sentences with concrete, checkable facts) and a decision.\n"
    "Decision definitions:\n"
    "- yes: your knowledge indicates the research evidence supports a positive answer to the question.\n"
    "- no: your knowledge indicates the research evidence supports a negative answer to the question.\n"
    "- maybe: the research evidence is genuinely mixed, conflicting or insufficient to determine "
    "the answer.\n"
    "Do not choose maybe merely because no abstract is provided. Do not force yes or no when you "
    "genuinely cannot tell."
)

# ---------------------------------------------------------------------------- C2 reviser v2
SYS_REVISE_V2 = (
    "You revise a draft answer to a yes/no/maybe research question using claim-level verification "
    "results. For each claim you get a verdict from a verifier that read retrieved PubMed abstracts, "
    "plus the PMID and the verbatim excerpt it relied on.\n\n"
    "Meaning of the verdicts:\n"
    "- supported: a retrieved abstract states or clearly implies the claim.\n"
    "- contradicted: a retrieved abstract states the opposite.\n"
    "- not_addressed: the retrieved abstracts do not speak to the claim. This does NOT mean the "
    "claim is false. It only means the evidence retrieved does not establish it either way.\n\n"
    "For every claim output exactly one status:\n"
    "- supported -> status 'supported'. Keep the claim text as is.\n"
    "- contradicted -> status 'corrected' or 'removed'. Use 'corrected' only if the excerpt itself "
    "states a replacement fact: write the corrected claim using only information stated in the "
    "excerpt, and do not add anything the excerpt does not say. Otherwise use 'removed' and leave "
    "text empty.\n"
    "- not_addressed -> status 'unverified'. Keep the claim text as is. Do not delete it, do not "
    "rewrite it as if evidence supported it, and do not call it false.\n"
    "Give a one-sentence note per claim explaining the status (for 'removed', explain the "
    "contradiction).\n\n"
    "Then decide the final answer yes, no or maybe. Reassess it yourself from the question, the "
    "draft answer, the verdicts and the excerpts. Do not simply copy the draft decision: change it "
    "if supported or contradicted evidence points elsewhere, and keep it if the evidence agrees.\n"
    "Rules for the decision:\n"
    "- Base it on the evidence that bears on the CENTRAL research question. Supported and "
    "contradicted claims are evidence; unverified claims are not evidence either way.\n"
    "- If supported or contradicted evidence settles the central question, answer yes or no, even "
    "when some side claims are unverified. An unverified claim alone is never a reason for maybe.\n"
    "- Answer maybe when the evidence available for the central question is insufficient to reach "
    "a yes/no conclusion (for example the claims that bear on it are all unverified, or the "
    "supported evidence is mixed or conflicting).\n"
    "Give a short rationale that says which claims the decision rests on.\n"
    "Do not mention PMIDs yourself; citations are attached to claims by the system."
)

SYS_CORRECTION_CHECK = (
    "You check a proposed correction of a medical claim that evidence contradicted. You get the "
    "original claim, the proposed corrected claim and ONE evidence excerpt. Answer two questions.\n"
    "1. entailed: true ONLY if every fact in the corrected claim (including every number, "
    "direction of effect and population) is stated in the excerpt. If the corrected claim adds, "
    "generalizes or infers anything the excerpt does not say, entailed=false.\n"
    "2. corrects_original: true ONLY if the corrected claim addresses the same subject and "
    "outcome as the original claim and fixes what the excerpt contradicts. An unrelated fact "
    "that merely appears in the excerpt is NOT a correction: corrects_original=false.\n"
    "Give a one-sentence reason."
)

# Verifier v2: identical to the V1 verifier except for the stricter excerpt-quoting rules.
SYS_VERIFY_V2 = (
    "You verify ONE medical claim against the provided PubMed abstracts only (ignore "
    "your own knowledge). Verdict: 'supported' if an abstract states or clearly implies "
    "it; 'contradicted' if an abstract states the opposite; 'not_addressed' if no "
    "abstract speaks to it. Do not call a claim contradicted just because it is "
    "missing. For supported/contradicted give the PMID and an excerpt from that abstract "
    "(at most 40 words); otherwise return empty strings for pmid and excerpt.\n"
    "Excerpt rules (the excerpt is checked by program against the abstract text):\n"
    "- Copy it character for character from the abstract of the PMID you cite. Do not "
    "paraphrase, reword, summarize, fix or reformat anything.\n"
    "- Prefer ONE contiguous span of the abstract. Do not stitch together separate sentences.\n"
    "- Do not shorten or alter parentheses, numbers, units, percentages, p-values or any other "
    "text inside the span. If a parenthesis opens inside the span, include it through its "
    "closing bracket.\n"
    "- If one contiguous span cannot hold the evidence, choose the single sentence that best "
    "supports the verdict rather than combining pieces.\n"
    "Add a one-sentence explanation (at most 30 words). Keep the whole answer short."
)

REVISION_STATUSES = ["supported", "corrected", "removed", "unverified"]
