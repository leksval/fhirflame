"""Offline integration tests. No patient data, hosted services or model credentials."""

import asyncio
import base64
import json
from pathlib import Path
import sys

import pytest

from src.fhirflame_mcp_server import FhirFlameMCPServer
from src.review import extract, review_lab
from src.workflow_orchestrator import process_text, WorkflowOrchestrator

ROOT = Path(__file__).resolve().parents[1]
NOTE = "Patient: Alex Example\nGlucose: 97 mg/dL\nSodium: 139 mmol/L\nPotassium: 4.2"
REQUEST = {"document_content": NOTE, "document_type": "lab_report", "generate_fhir": True}


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("FHIRFLAME_ALLOW_CLOUD", "false")
    monkeypatch.setenv("USE_REAL_OLLAMA", "false")
    monkeypatch.setenv("DB_BACKEND", "sqlite")
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "synthetic.db"))
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")


def decisions(rows):
    return [
        {
            "action": "approve" if r["unit"] else "hold",
            **{k: r[k] for k in ("source", "line", "value", "unit", "comparator")},
        }
        for r in rows
    ]


def types(bundle):
    return [e["resource"]["resourceType"] for e in bundle["entry"]]


@pytest.mark.parametrize("term", ["diabetes", "asthma", "pneumonia"])
@pytest.mark.parametrize(
    "prefix, context",
    [
        ("Current diagnosis: ", "present"),
        ("No history of ", "negated"),
        ("Family history: mother has ", "family"),
        ("Rule out ", "uncertain"),
    ],
)
@pytest.mark.asyncio
async def test_context(term, prefix, context):
    note = "Patient: Alex Example\n" + prefix + term + "."
    result = await process_text(note, generate_fhir=True)
    facts = json.loads(result["extracted_data"])
    mention = facts["mentions"][0]
    assert note[mention["start"] : mention["end"]] == term
    assert mention["context"] == context
    assert ("Condition" in types(result["fhir_bundle"])) == (context == "present")
    assert result["fhir_validation"]["is_valid"]


@pytest.mark.asyncio
async def test_distinct_mentions_and_no_order():
    result = await process_text(
        "Patient: Alex Example\nDiabetes and hypertension.\nMetformin 500 mg daily\nBP 120/80 mmHg",
        generate_fhir=True,
    )
    assert types(result["fhir_bundle"]) == [
        "Patient",
        "Condition",
        "Condition",
        "MedicationStatement",
        "Observation",
    ]
    assert result["fhir_validation"]["is_valid"]
    assert json.loads(result["extracted_data"])["medications"] == ["Metformin 500 mg daily"]


@pytest.mark.asyncio
async def test_no_placeholder_or_ignored_flags():
    server = FhirFlameMCPServer()
    for flag in ["generate_fhir", "extract_entities"]:
        result = await server.call_tool("process_medical_document", {**REQUEST, flag: False})
        assert not result.get("fhir_bundle")
        assert not result["metadata"]["fhir_generated"]
    result = await WorkflowOrchestrator().process_complete_workflow(
        medical_text="Appointment rescheduled.", use_advanced_llm=False
    )
    assert result["status"] == "no_output"
    assert "fhir_generation" not in result["workflow_metadata"]["stages_completed"]
    assert not result["workflow_metadata"]["fhir_generated"]


def test_decisions_are_complete_and_source_linked():
    rows = extract(NOTE)["observations"]
    assert len(rows) == 3
    choices = decisions(rows)
    for invalid in [
        choices[:-1],
        choices[::-1],
        choices + choices[:1],
        [*choices[:2], {**choices[-1], "action": "approve"}],
    ]:
        with pytest.raises(ValueError):
            review_lab(NOTE, invalid, "Alex Example")
    with pytest.raises(ValueError):
        review_lab(NOTE.replace("97", "98"), choices, "Alex Example")
    with pytest.raises(ValueError):
        review_lab(NOTE, choices, "")
    choices[0].update(value="95.5", comparator="<")
    result = review_lab(NOTE, choices, "Alex Example")
    assert result["success"]
    assert result["review"][0]["original"]["value"] == "97"
    entries = result["fhir_bundle"]["entry"]
    assert entries[1]["resource"]["valueQuantity"] == {"comparator": "<", "value": 95.5, "unit": "mg/dL"}
    assert entries[-1]["resource"]["result"] == [{"reference": e["fullUrl"]} for e in entries[1:3]]
    assert "Potassium" not in json.dumps(result["fhir_bundle"])


def test_fixture_coverage_and_no_default_units():
    source = (ROOT / "tests/medical_files/sample_lab_report.txt").read_text()
    rows = extract(source)["observations"]
    assert len(rows) == 17
    assert [(r["test"], r["comparator"]) for r in rows if not r["unit"]] == [("eGFR", ">")]
    result = review_lab(source, decisions(rows), "Alex Example")
    assert result["success"] and types(result["fhir_bundle"]).count("Observation") == 16


@pytest.mark.asyncio
async def test_gradio_state_and_download():
    from src.review_ui import start_review, decide, export_review, show_row

    state = await start_review(NOTE)
    assert "<mark" in show_row(state)[1]
    state = decide(state, "approve", "=", "98", "mg/dL")
    state = decide(state, "approve", "=", "139", "mmol/L")
    with pytest.raises(ValueError):
        decide(state, "approve", "=", "4.2", "")
    state = decide(state, "hold", "=", "4.2", "")
    link, result = export_review(state, "Alex Example", True)
    payload = base64.b64decode(link.split("base64,")[1].split('"')[0])
    assert json.loads(payload) == result["fhir_bundle"]
    assert result["validation"]["is_valid"]


def test_rest_roundtrip():
    from fastapi.testclient import TestClient
    from src.mcp_a2a_api import app, verify_token

    app.dependency_overrides[verify_token] = lambda: "synthetic-review"
    try:
        with TestClient(app) as client:
            response = client.post("/api/v1/process-document", json=REQUEST)
            assert response.status_code == 200
            draft = response.json()["data"]
            choices = decisions(draft["candidates"]["observations"])
            review = {"document_content": NOTE, "patient": "Alex Example", "decisions": choices}
            approved = client.post("/api/v1/review-lab", json=review)
            assert approved.status_code == 200
            bundle = approved.json()["data"]["fhir_bundle"]
            assert types(bundle) == ["Patient", "Observation", "Observation", "DiagnosticReport"]
            check = client.post("/api/v1/validate-fhir", json={"fhir_bundle": bundle})
            assert check.json()["data"]["validation_results"]["is_valid"]
            review["decisions"].pop()
            assert client.post("/api/v1/review-lab", json=review).status_code == 422
    finally:
        app.dependency_overrides.pop(verify_token)


@pytest.mark.asyncio
async def test_stdio_roundtrip():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-X", "utf8", str(ROOT / "mcp_stdio.py")],
        env={"PYTHON_DOTENV_DISABLED": "1", "USE_REAL_OLLAMA": "false"},
    )
    async with asyncio.timeout(35), stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()
        assert {t.name for t in (await client.list_tools()).tools} == set(FhirFlameMCPServer.tools)
        draft = await client.call_tool("process_medical_document", REQUEST)
        rows = json.loads(draft.content[0].text)["candidates"]["observations"]
        review = await client.call_tool(
            "review_lab_report",
            {"document_content": NOTE, "patient": "Alex Example", "decisions": decisions(rows)},
        )
        bundle = json.loads(review.content[0].text)["fhir_bundle"]
        assert types(bundle).count("Observation") == 2
        check = await client.call_tool("validate_fhir_bundle", {"fhir_bundle": bundle})
        assert json.loads(check.content[0].text)["validation_results"]["is_valid"]


def test_inline_code_and_repeated_values_stay_at_their_source():
    text = "Patient: Alex Example\nGlucose [LOINC 2345-7]: <97 mg/dL\nGlucose: 97 mg/dL"
    rows = extract(text)["observations"]
    assert [row["line"] for row in rows] == [2, 3]
    result = review_lab(text, decisions(rows), "Alex Example")
    assert result["success"]
    first, second = [entry["resource"] for entry in result["fhir_bundle"]["entry"][1:3]]
    assert first["code"]["coding"] == [{"system": "http://loinc.org", "code": "2345-7"}]
    assert "coding" not in second["code"]
    assert not result["validation"]["terminology_checked"]


@pytest.mark.asyncio
async def test_untrusted_suggestions_stay_out_of_draft(monkeypatch):
    from src.codellama_processor import CodeLlamaProcessor
    from unittest.mock import AsyncMock

    monkeypatch.setenv("USE_REAL_OLLAMA", "true")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    mock = AsyncMock(
        return_value={"processing_mode": "real_ollama", "extracted_data": {"conditions": ["diabetes"]}}
    )
    monkeypatch.setattr(CodeLlamaProcessor, "_process_with_real_ollama", mock)
    result = await process_text("Patient: Alex Example\nNo diabetes.", generate_fhir=True)
    assert types(result["fhir_bundle"]) == ["Patient"]
    mock.assert_awaited_once()
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://example.invalid")
    result = await process_text("Patient: Alex Example\nNo diabetes.", generate_fhir=True)
    assert result["metadata"]["model_used"] == "rules"
    mock.assert_awaited_once()
