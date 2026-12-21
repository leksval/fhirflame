from src.review import extract
from src.result_views import draft_summary, imaging_summary, reviewed_summary


def test_each_batch_view_receives_completion_and_stops_its_timer(monkeypatch):
    import frontend_ui

    completed = {"status": "completed", "processed": 5, "total": 5, "total_time": 6.1}
    monkeypatch.setattr(frontend_ui.batch_processor, "get_status", lambda: completed)
    for _ in range(2):
        message, _, results, stop, timer = frontend_ui.poll_sample_batch()
        assert "5 of 5" in message and results["processed"] == 5
        assert not timer["active"] and not stop["visible"]


def test_draft_context_and_missing_units_remain_visible():
    facts = extract(
        "Patient: Alex Example\nNo asthma.\nFamily history of diabetes.\n"
        "Metformin 500 mg daily\nBP 138/84 mmHg\nPotassium: 4.2"
    )
    view = draft_summary("ok", facts, None, False, "example/<sample>.pdf")
    assert "Family history" in view and "Negated or stopped" in view
    assert "Conditions mentioned" not in view
    assert "Metformin 500 mg daily" in view and "138/84 mmHg" in view
    assert "Unit missing or unsupported" in view and "R4 draft not requested" in view
    assert "&lt;sample&gt;.pdf" in view and "example/" not in view


def test_imaging_summary_is_metadata_only():
    info = {"patient_info": {"name": "Alex <Example>"}, "study_info": {"modality": "CR"},
            "file_info": {"filename": "synthetic-study.dcm"}}
    bundle = {"entry": [
        {"resource": {"resourceType": "Patient", "identifier": [{"value": "TEST-001"}]}},
        {"resource": {"resourceType": "ImagingStudy", "started": "2026-01-03",
                      "description": "Chest <study>", "modality": [{"code": "CR"}]}},
    ]}
    view = imaging_summary("ok", info, bundle)
    for text in ("Alex &lt;Example&gt;", "Chest &lt;study&gt;", "TEST-001", "2026-01-03", "CR",
                 "Metadata only", "No image interpretation"):
        assert text in view
    assert "<study>" not in view
    assert "failed" in imaging_summary("Read failed", {}, {})


def test_summary_distinguishes_approved_edits_from_held_source_values():
    result = {"review": [
        {"original": {"test": "Chloride", "value": "102", "unit": "mmol/L"},
         "decision": {"action": "approve", "value": "101", "unit": "mmol/L"}},
        {"original": {"test": "Potassium", "value": "4.2", "unit": ""},
         "decision": {"action": "hold", "value": "4.2", "unit": "mmol/L"}},
    ]}
    view = reviewed_summary("Alex Example", result)
    assert "101 mmol/L" in view and "102 mmol/L" not in view
    assert "Held · excluded" in view and "4.2 mmol/L" not in view
