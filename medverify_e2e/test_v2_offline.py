"""Offline tests for V2 evidence validation and correction enforcement. No API calls."""
from medverify_e2e.pipeline_v2 import enforce, render_answer, validate_evidence

DOCS = [{"pmid": "111", "abstract": "RESULTS: Metformin lowered HbA1c by 1.2% versus placebo (p<0.01)."},
        {"pmid": "222", "abstract": "RESULTS: Drug X did not reduce mortality."}]


def test_validation():
    ok = lambda v, p, e: validate_evidence(v, p, e, DOCS)
    assert ok("supported", "111", "Metformin lowered HbA1c by 1.2% versus placebo") == []
    assert ok("supported", "111", "metformin  LOWERED hba1c by 1.2% versus placebo (p<0.01).") == []
    assert ok("supported", "111", "Metformin ... placebo (p<0.01)") == []        # gap marker
    assert ok("supported", "111", "Metformin raised HbA1c") == ["excerpt_not_verbatim"]
    assert ok("supported", "111", "Drug X did not reduce mortality") == ["excerpt_not_verbatim"]  # wrong PMID
    assert ok("supported", "999", "anything") == ["pmid_not_in_retrieved"]
    assert ok("contradicted", "", "") == ["pmid_missing", "excerpt_empty"]
    assert ok("not_addressed", "", "") == []


def _claim(cid, verdict, pmid="", excerpt="", flags=None):
    f = flags or []
    return {"id": cid, "text": f"claim {cid}", "verdict": verdict, "pmid": pmid, "excerpt": excerpt,
            "explanation": "e", "evidence_flags": f,
            "effective_verdict": "not_addressed" if f else verdict}


def test_enforcement():
    cl = [_claim("A1", "supported", "111", "ex1"),
          _claim("A2", "not_addressed"),
          _claim("A3", "contradicted", "222", "Drug X reduced mortality by 12%"),
          _claim("A4", "contradicted", "222", "Drug X reduced mortality by 12%"),
          _claim("A5", "contradicted", "222", "Drug X reduced mortality by 12%"),
          _claim("A6", "supported", "111", "bad", flags=["excerpt_not_verbatim"])]
    m = [{"claim_id": "A1", "status": "removed", "text": "", "note": ""},          # slip
         {"claim_id": "A2", "status": "removed", "text": "", "note": ""},          # slip
         {"claim_id": "A3", "status": "corrected", "text": "Drug X reduces mortality by 12%.", "note": ""},
         {"claim_id": "A4", "status": "corrected", "text": "Drug X reduces mortality by 30%.", "note": ""},  # invented number
         {"claim_id": "A5", "status": "corrected", "text": "Drug X is lifesaving.", "note": ""},          # entail fails
         {"claim_id": "A6", "status": "supported", "text": "", "note": ""},        # invalid evidence
         {"claim_id": "A9", "status": "removed", "text": "", "note": ""}]          # unknown id
    entail = lambda orig, t, e: (("lifesaving" not in t), "not stated")
    items, log = enforce(cl, m, entail)
    st = {i["claim_id"]: i["status"] for i in items}
    assert st == {"A1": "supported", "A2": "unverified", "A3": "corrected", "A4": "removed",
                  "A5": "removed", "A6": "unverified"}, st
    by = {i["claim_id"]: i for i in items}
    assert by["A2"]["pmid"] == "" and by["A6"]["pmid"] == ""        # no citation on unverified
    assert by["A4"]["text"] == "" and by["A5"]["text"] == ""         # no replacement invented
    assert by["A3"]["pmid"] == "222"
    rules = sorted((e["claim_id"], e["rule"]) for e in log)
    assert ("A4", "correction_rejected") in rules and ("A5", "correction_rejected") in rules
    assert ("A1", "supported_claim_status_changed") in rules
    assert ("A2", "unaddressed_claim_status_changed") in rules
    assert ("A9", "unknown_claim_id") in rules
    assert ("A6", "unaddressed_claim_status_changed") in rules
    txt = render_answer([dict(i, original_text=f"claim {i['claim_id']}") for i in items])
    assert "Unverified" in txt and "Removed" in txt and "Corrected" in txt


def test_safeguards():
    ok = lambda v, p, e: validate_evidence(v, p, e, DOCS)
    # empty fragments
    assert ok("supported", "111", "...") == ["excerpt_empty"]
    assert ok("supported", "111", " ... \u2026 ") == ["excerpt_empty"]
    # order of fragments
    assert ok("supported", "111", "Metformin lowered ... placebo (p<0.01)") == []
    assert ok("supported", "111", "placebo (p<0.01) ... Metformin lowered") == ["excerpt_not_verbatim"]

    cl = [_claim("A1", "contradicted", "222", "Drug X did not reduce mortality")]
    m = [{"claim_id": "A1", "status": "corrected", "text": "Drug X did not reduce mortality.", "note": ""}]

    def run(entail):
        items, log = enforce(cl, m, entail)
        return items[0]["status"], [e["rule"] for e in log], [e["detail"] for e in log]

    assert run(lambda o, t, e: (True, "ok"))[0] == "corrected"
    # numeric pre-filter alone never authorizes: checker missing, rejecting, erroring, non-True
    assert run(None)[0] == "removed"
    assert run(lambda o, t, e: (False, "unrelated"))[0] == "removed"
    assert run(lambda o, t, e: ("yes", "bad type"))[0] == "removed"

    def boom(o, t, e):
        raise ValueError("invalid checker response")
    s, rules, det = run(boom)
    assert s == "removed" and rules == ["correction_rejected"] and "checker error" in det[0]

    # original claim is passed to the checker
    seen = {}
    def spy(o, t, e):
        seen.update(o=o, t=t, e=e)
        return True, ""
    run(spy)
    assert seen == {"o": "claim A1", "t": "Drug X did not reduce mortality.",
                    "e": "Drug X did not reduce mortality"}


def test_make_entail_types():
    from medverify_e2e.pipeline_v2 import make_entail

    class Fake:
        def __init__(self, resp): self.resp = resp
        def call(self, *a, **k): return dict(self.resp)
    good = {"entailed": True, "corrects_original": True, "reason": "r"}
    assert make_entail(Fake(good), [])("o", "t", "e") == (True, "r")
    assert make_entail(Fake(dict(good, corrects_original=False)), [])("o", "t", "e")[0] is False
    for bad in ({"entailed": "true", "corrects_original": True},
                {"entailed": 1, "corrects_original": True},
                {"entailed": True},
                {"entailed": True, "corrects_original": None}):
        try:
            make_entail(Fake(bad), [])("o", "t", "e")
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid response {bad}")


if __name__ == "__main__":
    test_validation()
    test_enforcement()
    test_safeguards()
    test_make_entail_types()
    print("all V2 offline tests passed")
