"""Endpoint contract tests for the OfferCheck backend (app/main.py).

test_cues.py covers the deterministic cue extractor; this file covers the
HTTP surface the UI actually consumes: the abstain path below MIN_CHARS,
the band thresholds, the response schema, and the standing safety
invariant that the API never issues a "safe / legitimate" verdict - the
lowest band is explicitly "no strong signals found" with a NOT-proof
caveat.

Runs as a plain script (python tests/test_api.py) or under pytest. Needs
the app dependencies installed (fastapi, joblib, scikit-learn, scipy,
numpy) and loads the committed model, exactly as the server does.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))

from fastapi.testclient import TestClient

import main

client = TestClient(main.app)

SCAMMY = (
    "We are a confidential company. Earn $500 per day working from home with "
    "guaranteed income. No interview needed, this is a direct joining offer. "
    "A registration fee of $50 is required before you start. Send your bank "
    "account number to hr.recruiter2026@gmail.com and message us on WhatsApp. "
    "Urgent hiring, apply immediately, limited slots available."
)

CLEAN = (
    "We are hiring a junior accountant to join our finance team in Pune. "
    "Responsibilities include maintaining ledgers, reconciling accounts, "
    "assisting with the monthly close, and preparing GST filings. "
    "Requirements: BCom or equivalent, two years of experience with Tally or "
    "similar accounting software, and strong attention to detail. Salary is "
    "commensurate with experience. Please apply through our careers portal."
)


def test_short_text_abstains():
    r = client.post("/api/screen", json={"text": "too short"}).json()
    assert r["verdict"] == "abstain"
    assert r["cues"] == [] and r["signals"] is None
    assert len(r["checklist"]) >= 5


def test_abstain_boundary_is_after_whitespace_normalization():
    # The limit applies to the normalized text: leading/trailing space is
    # stripped and each interior whitespace run counts as one character.
    assert client.post("/api/screen", json={"text": "a" * 119}).json()["verdict"] == "abstain"
    assert client.post("/api/screen", json={"text": "a" * 120}).json()["verdict"] == "screened"
    # 127 raw chars, but the 9-char whitespace run collapses to one space:
    # normalized length is 119, so it abstains.
    runny = "a" * 60 + " " * 5 + "\n\t  " + "b" * 58
    assert len(runny) == 127
    assert client.post("/api/screen", json={"text": runny}).json()["verdict"] == "abstain"


def test_band_thresholds():
    assert main.band(1.0)["band"] == "high"
    assert main.band(0.30)["band"] == "high"        # inclusive top edge
    assert main.band(0.2999)["band"] == "uncertain"
    assert main.band(0.08)["band"] == "uncertain"   # inclusive middle edge
    assert main.band(0.0799)["band"] == "low"
    assert main.band(0.0)["band"] == "low"


def test_lowest_band_never_claims_legitimacy():
    low = main.band(0.0)
    assert low["band"] == "low"
    assert low["label"] == "No strong scam signals found"
    assert "NOT proof" in low["detail"], "the low band must keep its not-proof caveat"


def test_scammy_listing_screens_with_cues():
    r = client.post("/api/screen", json={"text": SCAMMY}).json()
    assert r["verdict"] == "screened"
    assert r["band"] in {"high", "uncertain", "low"}
    ids = {c["id"] for c in r["cues"]}
    assert "payment_request" in ids and "financial_data" in ids
    s = r["signals"]
    assert s["cue_count"] == len(r["cues"])
    assert s["high_severity_cues"] == sum(1 for c in r["cues"] if c["severity"] == "high")
    assert s["model_band"] == r["band"]
    assert "EMSCAD" in r["method"]


def test_clean_listing_triggers_no_deterministic_cues():
    r = client.post("/api/screen", json={"text": CLEAN}).json()
    assert r["verdict"] == "screened"
    assert r["cues"] == [], "a plain listing must not trigger deterministic cues"
    assert r["signals"]["cue_count"] == 0
    assert r["signals"]["high_severity_cues"] == 0
    # The model path is independent of the cue path by design: cue-free
    # text may still land above the low band, and cue absence must never
    # force the verdict toward "safe". Pin only what must hold.
    assert r["band"] in {"high", "uncertain", "low"}


def test_health_endpoint():
    assert client.get("/api/health").json() == {"ok": True}


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("api contract OK: abstain + bands + schema + no-safe-verdict invariant")


def test_oversized_text_refused():
    r = client.post("/api/screen", json={"text": "x" * (main.MAX_CHARS + 1)})
    assert r.status_code == 413
    assert r.json()["verdict"] == "too_long"
    # exactly at the limit still processes normally
    ok = client.post("/api/screen", json={"text": "x" * main.MAX_CHARS})
    assert ok.status_code == 200


def test_security_headers_on_all_responses():
    for r in (client.get("/"), client.get("/api/health"),
              client.post("/api/screen", json={"text": CLEAN})):
        assert r.headers["X-Content-Type-Options"] == "nosniff"
        assert r.headers["X-Frame-Options"] == "DENY"
        assert r.headers["Referrer-Policy"] == "no-referrer"
        assert "default-src 'self'" in r.headers["Content-Security-Policy"]
