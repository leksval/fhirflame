"""Integration checks for the current job store, queue and System tab."""

import inspect
import asyncio
from unittest.mock import AsyncMock

import pytest


@pytest.fixture
def jobs(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "jobs.db"))
    import app
    from database import DatabaseManager

    monkeypatch.setattr(app, "db_manager", DatabaseManager())
    return app.UnifiedJobManager()


def test_processing_queue(jobs):
    job_id = jobs.add_processing_job("file", "synthetic.pdf")
    assert dict(jobs.get_dashboard_metrics())["Active"] == 1
    assert jobs.get_jobs_history()[0][:3] == ["synthetic.pdf", "File", "Processing"]
    jobs.update_job_completion(job_id, True, {"processing_time": "0.5s", "entities_found": 5})
    assert jobs.get_jobs_history()[0][:3] == ["synthetic.pdf", "File", "Success"]
    metrics = dict(jobs.get_dashboard_metrics())
    assert metrics["Active"] == 0 and metrics["Completed"] == 1
    assert metrics["Job success rate"] == "100.0%"


def test_persisted_history_distinguishes_failures_and_cancellations(jobs):
    from app import UnifiedJobManager

    for kind, success, cancelled in [("text", True, False), ("file", False, False), ("dicom", False, True)]:
        job_id = jobs.add_processing_job(kind, "Synthetic " + kind)
        jobs.update_job_completion(job_id, success, {"cancelled": cancelled})
    restored = UnifiedJobManager()
    metrics = dict(restored.get_dashboard_metrics())
    assert metrics == {
        "Saved jobs": 3, "Completed": 2, "Failed": 1, "Cancelled": 1,
        "Active": 0, "Job success rate": "50.0%",
    }
    assert {row[1]: row[2] for row in restored.get_jobs_history()} == {
        "Text": "Success", "File": "Failed", "DICOM": "Cancelled"
    }
    assert "1 cancelled" in restored.get_dashboard_status()


def test_gradio_interface(jobs):
    import app
    from frontend_ui import create_medical_ui

    ui = create_medical_ui(**{key: getattr(app, key) for key in inspect.signature(create_medical_ui).parameters})
    tabs = {component["props"]["label"] for component in ui.config["components"] if component["type"] == "tabitem"}
    assert {"System", "Lab review", "File drafts", "Text drafts", "Sample batch", "DICOM metadata"} <= tabs
    actions = {fn.name: fn for fn in ui.fns.values()}
    assert len(actions["poll_sample_batch"].outputs) == 5


def test_submission_counts_measurements_and_records_cancellation(jobs, monkeypatch, tmp_path):
    import app

    monkeypatch.setattr(app, "job_manager", jobs)
    monkeypatch.setattr(app, "enforce_rate_limit", lambda *a, **kw: None)
    monkeypatch.setenv("USE_REAL_OLLAMA", "false")
    text = "Patient: Alex Example\nGlucose: 97 mg/dL"
    path = tmp_path / "synthetic.txt"
    path.write_text(text, encoding="utf-8")
    assert app.process_file_only(path)[2]["entry"]
    assert app.process_text_only(text)[2]["entry"]
    stored = app.db_manager.get_jobs_history()
    assert len(stored) == 2 and all(row["entities_found"] == 1 for row in stored)
    monkeypatch.setattr(app, "_process_text_async", AsyncMock(side_effect=asyncio.CancelledError))
    assert "cancelled" in app.process_text_only(text)[0]
    metrics = dict(jobs.get_dashboard_metrics())
    assert metrics["Cancelled"] == 1 and metrics["Failed"] == metrics["Active"] == 0
    app.cancel_current_task("text_task")
    assert app.running_tasks["text_task"] is None
