"""Keep the static website's example in sync with the real lab review workflow."""

import json
from pathlib import Path

import pytest

from src.review_ui import SAMPLE, decide, export_review, reviewed_csv, start_review


ROOT = Path(__file__).resolve().parents[1]


def normalize_ids(bundle):
    """Keep resource links significant while ignoring newly allocated UUIDs."""
    encoded = json.dumps(bundle, sort_keys=True)
    for i, entry in enumerate(bundle["entry"]):
        uid = entry["resource"]["id"]
        assert entry["fullUrl"] == "urn:uuid:" + uid
        encoded = encoded.replace(uid, f"resource-{i}")
    return json.loads(encoded)


@pytest.mark.asyncio
async def test_saved_example_matches_app(monkeypatch):
    monkeypatch.delenv("FHIRFLAME_VALIDATOR_URL", raising=False)
    monkeypatch.delenv("FHIRFLAME_BUNDLE_PROFILE", raising=False)
    script = (ROOT / "static/lab-example.js").read_text(encoding="utf-8")
    saved = json.loads(script.split("const labExample = ", 1)[1].strip().removesuffix(";"))
    assert saved["text"] == SAMPLE
    session = await start_review(SAMPLE)
    for row in session["rows"]:
        action = "approve" if row["unit"] else "hold"
        session = decide(session, action, row["comparator"], row["value"], row["unit"])
    links, actual = export_review(session, session["patient"], True)
    assert actual["success"] and saved["success"]
    assert "reviewed-r4.json" in links and "reviewed-results.csv" in links
    for key in ("review", "validation", "coverage", "unrecognized"):
        assert saved[key] == actual[key]
    assert normalize_ids(saved["fhir_bundle"]) == normalize_ids(actual["fhir_bundle"])
    assert saved["csv"].encode("utf-8") == reviewed_csv(actual)
    assert "Potassium" not in saved["csv"]
    assert session["patient"] not in saved["csv"]
