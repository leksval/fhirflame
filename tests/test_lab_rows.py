"""Synthetic extraction and export regression cases."""

import base64
import csv
import io
import re

import gradio as gr
import pytest

from src.lab_rows import suggest_unit
from src.review import build_bundle, extract, review_lab
from src.review_ui import (
    SAMPLE,
    coverage_html,
    create_review_tab,
    decide,
    export_review,
    fill_unit,
    show_row,
    start_review,
    unit_prompt,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("USE_REAL_OLLAMA", "false")
    monkeypatch.setenv("FHIRFLAME_ALLOW_CLOUD", "false")


def observations(bundle):
    return [e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == "Observation"]


def approve(source, **changes):
    rows = extract(source)["observations"]
    decisions = [
        {
            "action": "approve",
            **{k: row[k] for k in ("source", "line", "value", "unit", "comparator")},
            **changes,
        }
        for row in rows
    ]
    return review_lab(source, decisions, "Alex Example")


@pytest.mark.parametrize("second", ["Patient: Sam Sample", "Pt: Sam", "MRN: 12", "Patient ID: 77"])
def test_conflicting_headers_block_both_paths(second):
    text = (
        "Patient: Alex Example\nMRN: 11\nPatient ID: 76\nNa: 138 mmol/L\n[PAGE 2]\n"
        + second
        + "\nK: 4 mmol/L"
    )
    with pytest.raises(ValueError, match="Conflicting patient"):
        extract(text)
    with pytest.raises(ValueError, match="Conflicting patient"):
        review_lab(text, [], "Alex Example")


def test_repeated_headers_and_surname():
    text = "Patient: Example, Alex   MRN: 11\n[PAGE 2]\nPatient Name: EXAMPLE,  Alex\nMRN: 11"
    assert extract(text)["patient"] == "Example, Alex"
    with pytest.raises(ValueError, match="Conflicting patient"):
        extract(text.replace("EXAMPLE,  Alex", "Example, Sam"))


@pytest.mark.parametrize("word", ["fasting", "pending", "e3", "unknown", "High"])
def test_words_are_never_units(word):
    text = "Glucose: 99 " + word
    facts = extract(text)
    assert facts["observations"][0]["unit"] == ""
    assert facts["coverage"]["missing_units"] == 1
    assert build_bundle(facts) is None
    with pytest.raises(ValueError, match="unit"):
        approve(text, unit=word)


@pytest.mark.parametrize("token, number", [("5,6", 5.6), ("1.2e3", 1200), ("2E-2", 0.02), ("-.5", -0.5)])
def test_numeric_round_trip(token, number):
    text = f"Glucose: <{token} mg/dL"
    result = approve(text)
    assert result["success"]
    assert result["review"][0]["original"]["source"] == text
    assert observations(result["fhir_bundle"])[0]["valueQuantity"] == {
        "value": number,
        "comparator": "<",
        "unit": "mg/dL",
    }


@pytest.mark.parametrize("token", ["1,200", "10.1.2", "1e9999", "1e-99", "2-4", "pending"])
def test_ambiguous_or_unreadable_results_are_skipped(token):
    text = f"Glucose: {token} mg/dL"
    facts = extract(text)
    assert not facts["observations"]
    assert facts["unrecognized"][0]["source"] == text


def test_same_line_source_spans_and_aliases():
    text = (
        "Patient: Alex Example\r\n[PAGE 2]\r\nNa: 139 mmol/L   K: 4 mmol/L; Cl: 102 mmol/L | CRP: 2 mg/L"
    )
    rows = extract(text)["observations"]
    assert [r["test"] for r in rows] == ["Sodium", "Potassium", "Chloride", "C-reactive protein"]
    assert all(
        r["line"] == 3 and r["page"] == 2 and text[r["start"] : r["end"]] == r["source"] for r in rows
    )
    assert len(observations(approve(text)["fhir_bundle"])) == 4


def test_duplicates_omitted_from_draft_and_explicitly_reviewable():
    text = "Glucose: 97 mg/dL\n[PAGE 2]\nGlucose: 97 mg/dL\nGlucose: 98 mg/dL"
    facts = extract(text)
    assert facts["observations"][1]["duplicate_of"] == 1
    assert facts["coverage"]["duplicates"] == 1
    assert len(observations(build_bundle(facts))) == 2
    assert len(observations(approve(text)["fhir_bundle"])) == 3


def test_annotations_are_source_only_and_edits_do_not_reuse_stale_flags():
    text = "Glucose: 126 mg/dL (High - Normal: 70-100)"
    obs = observations(approve(text)["fhir_bundle"])[0]
    assert obs["referenceRange"] == [{"text": "Normal: 70-100"}]
    assert obs["interpretation"] == [{"text": "High"}]
    for changes in ({"value": "97"}, {"comparator": "<"}, {"unit": "mmol/L"}):
        result = approve(text, **changes)
        obs = observations(result["fhir_bundle"])[0]
        assert "interpretation" not in obs
        assert ("referenceRange" in obs) == ("unit" not in changes)
        assert result["review"][0]["original"]["flag"] == "High"
    no_flag = approve("Glucose: 126 mg/dL (Normal: 70-100)")
    assert "interpretation" not in observations(no_flag["fhir_bundle"])[0]


@pytest.mark.asyncio
async def test_mixed_report_coverage_highlight_and_csv():
    text = (
        "Patient: Alex Example\nCollection date: 2026-01-03\nDOB: 1978-04-04\n"
        "Glucose: 5,6 mmol/L H (Reference: 4,0-5,0)   Sodium: 139 mmol/L\n"
        "Mystery: 2 mg/L <b>text</b>\nK: 4.2"
    )
    state = await start_review(text)
    assert state["coverage"] == {"recognized": 3, "missing_units": 1, "duplicates": 0, "unrecognized": 1}
    source = show_row(state)[1]
    assert "&lt;b&gt;text&lt;/b&gt;" in source and "1 skipped" in source
    assert "</mark>   Sodium" in source
    state = decide(state, "approve", "=", "5.6", "mmol/L")
    state = decide(state, "approve", "=", "138", "mmol/L")
    state = decide(state, "hold", "=", "4.2", "")
    links, result = export_review(state, "Alex Example", True)
    assert result["unrecognized"][0]["line"] == 5
    payload = re.search(r'data:text/csv;base64,([^"]+)', links)[1]
    content = base64.b64decode(payload).decode("utf-8-sig")
    assert "Alex" not in content and "Mystery" not in content
    rows = list(csv.DictReader(io.StringIO(content)))
    assert [(r["test"], r["value"]) for r in rows] == [("Glucose", "5.6"), ("Sodium", "138")]
    assert rows[0]["flag"] == "H" and rows[0]["reference_range"] == "Reference: 4,0-5,0"


@pytest.mark.asyncio
async def test_only_unsupported_rows_are_visible():
    state = await start_review("Target glucose: 97 mg/dL\nMystery: 30 mg/L")
    assert not state["rows"]
    assert "Mystery: 30 mg/L" in coverage_html(state)


def test_column_spacing_pending_and_trailing_flags():
    text = "Glucose: 97   mg/dL   Sodium: 139 mmol/L (Ref: 135-145) [H]   K: pending"
    facts = extract(text)
    first, second = facts["observations"]
    assert first["unit"] == "mg/dL"
    assert (second["flag"], second["reference_range"]) == ("H", "Ref: 135-145")
    assert facts["unrecognized"][0]["source"] == "K: pending"


def test_numeric_pt_is_not_a_second_patient_name():
    facts = extract("Patient: Alex Example\nPT: 12 s")
    assert facts["patient"] == "Alex Example"
    assert facts["unrecognized"][0]["source"] == "PT: 12 s"


@pytest.mark.asyncio
async def test_invalid_approval_only_updates_inline_feedback_and_export_controls():
    with gr.Blocks() as ui:
        create_review_tab(gr.Textbox())
    buttons = {
        ui.blocks[target].elem_id: fn.fn
        for fn in ui.fns.values()
        for target, event in fn.targets
        if event == "click"
    }
    approve = buttons["lab-approve"]
    state = approve(await start_review(SAMPLE), "=", "139", "mmol/L")[0]
    for number, unit, field in [("4.2", "", "unit"), ("4.2", "xyz", "unit"), ("bad", "mmol/L", "value")]:
        updates = approve(state, "=", number, unit)
        assert len(updates) == 5  # Feedback, confirmation, export, previous downloads and details.
        assert state["index"] == 1 and state["decisions"][1] is None
        assert state["decisions"][0]["action"] == "approve"
        message = next(v for k, v in updates.items() if "ff-review-feedback" in k.elem_classes)
        assert 'role="alert"' in message and f'data-field="{field}"' in message
        assert "line 6" in message.lower()
        assert not next(v for k, v in updates.items() if k.elem_id == "lab-export")["interactive"]
    held = buttons["lab-hold"](state, "=", "4.2", "")
    assert held[-1] == "" and held[0]["index"] == 2
    assert held[0]["decisions"][1]["action"] == "hold"
    message, details = export_review(held[0], state["patient"], False)
    assert 'role="alert"' in message and details is None


@pytest.mark.asyncio
async def test_unit_fill_is_optional_editable_and_source_linked():
    state = await start_review(SAMPLE)
    state = decide(state, "approve", "=", "139", "mmol/L")
    rendered = show_row(state)
    assert rendered[6] == ""
    hint, button = rendered[-2:]
    assert "Sodium (line 5)" in hint and "Chloride (line 7)" in hint
    assert button["value"] == "Fill mmol/L" and button["visible"]
    with pytest.raises(gr.Error):
        fill_unit(state, 0, "")
    with pytest.raises(gr.Error):
        fill_unit(state, 1, "mEq/L")
    assert not unit_prompt(state, "mEq/L")[1]["visible"]
    unit, _, hidden, confirmed, export, link, details = fill_unit(state, 1, "")
    assert unit == "mmol/L" and not hidden["visible"]
    assert not confirmed and not export["interactive"] and not link and details is None
    assert state["decisions"][1] is None and state["rows"][1]["unit"] == ""
    assert state["coverage"]["missing_units"] == 1
    assert len(observations(build_bundle(extract(SAMPLE)))) == 3
    state = decide(state, "approve", "=", "4.2", unit)
    state = decide(state, "approve", "=", "102", "mmol/L")
    state = decide(state, "approve", "=", "97", "mg/dL")
    _, result = export_review(state, state["patient"], True)
    assert result["review"][1]["original"]["unit"] == ""
    assert observations(result["fhir_bundle"])[1]["valueQuantity"]["unit"] == unit


@pytest.mark.parametrize(
    "source",
    [
        "K: 4.2",
        "K: 4.2\nNa: 138 mmol/L\nNa: 138 mmol/L",
        "K: 4.2\nNa: 139 mmol/L\nCl: 102 mEq/L",
        "K: 4.2\nNa: 139 mg/dL\nCl: 102 mg/dL",
        "K: 4.2\n[PAGE 2]\nNa: 139 mmol/L\nCl: 102 mmol/L",
        "K: 4.2\nNa: 139 mmol/L\n\nCl: 102 mmol/L",
        "K: 4.2\nK: 4.3 mmol/L\nK: 4.1 mEq/L",
        "Glucose: 97 oddUnit\nGlucose: 98 mg/dL",
        "Glucose: 97 mg/dL\nGlucose: 98 mg/dL",
        "Glucose [1234-5]: 97\nGlucose [2345-7]: 98 mg/dL",
        "Glucose: 97\nNa: 138 mmol/L\nCl: 102 mmol/L",
    ],
)
def test_unit_suggestion_requires_consistent_relevant_evidence(source):
    rows = extract(source)["observations"]
    assert suggest_unit(rows, [None] * len(rows), 0) is None


def test_unit_suggestion_prefers_same_test_and_ignores_unrelated_values():
    rows = extract("K: 4.2\nNa: 139 mmol/L\nCl: 102 mmol/L\nPotassium: 4.1 mEq/L")["observations"]
    assert suggest_unit(rows, [None] * 4, 0) == ("mEq/L", [rows[3]])
    rows = extract("Glucose: 97\nGlucose: 98 mg/dL")["observations"]
    assert suggest_unit(rows, [None, None], 0) == ("mg/dL", [rows[1]])


@pytest.mark.parametrize("action, unit", [("hold", "mmol/L"), ("approve", "mEq/L")])
@pytest.mark.asyncio
async def test_held_or_corrected_rows_cannot_supply_a_unit(action, unit):
    state = decide(await start_review(SAMPLE), action, "=", "139", unit)
    assert not show_row(state)[-1]["visible"]
    with pytest.raises(gr.Error):
        fill_unit(state, 1, "")
