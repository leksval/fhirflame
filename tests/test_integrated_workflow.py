"""Exercise the same local pipeline used by file and text drafts."""

import json
from unittest.mock import AsyncMock

import pytest

from src.workflow_orchestrator import WorkflowOrchestrator


NOTE = "Patient: Alex Example\nHypertension\nMetformin 500 mg daily\nGlucose: 97 mg/dL"


@pytest.fixture
def workflow(monkeypatch):
    monkeypatch.setenv("FHIRFLAME_ALLOW_CLOUD", "false")
    monkeypatch.setenv("USE_REAL_OLLAMA", "false")
    monkeypatch.delenv("FHIRFLAME_VALIDATOR_URL", raising=False)
    monkeypatch.delenv("FHIRFLAME_BUNDLE_PROFILE", raising=False)
    return WorkflowOrchestrator()


def test_status_is_serializable_and_only_lists_enabled_routes(workflow, monkeypatch):
    monkeypatch.setattr("src.workflow_orchestrator.shutil.which", lambda name: None)
    status = workflow.get_workflow_status()
    json.dumps(status)
    assert not status["available_ocr_methods"]["mistral"]["available"]
    assert not status["available_ocr_methods"]["local"]["available"]
    assert not status["available_llm_models"]["huggingface"]["available"]
    assert not status["available_llm_models"]["codellama"]["available"]
    assert status["default_configuration"]["llm_model"] == "nlp_basic"
    assert [m["value"] for m in workflow.get_available_models()["llm_models"] if m["available"]] == ["basic"]


@pytest.mark.asyncio
@pytest.mark.parametrize("as_file", [True, False])
async def test_complete_workflow_integration(workflow, as_file):
    args = {"document_bytes": NOTE.encode(), "filename": "visit.txt"} if as_file else {"medical_text": NOTE}
    result = await workflow.process_complete_workflow(**args)
    assert result["status"] == "success"
    assert result["text_extraction"]["extracted_text"] == NOTE
    meta = result["workflow_metadata"]
    assert meta["ocr_method"] == ("local" if as_file else "direct_input")
    assert meta["llm_model"] == "rules" and not meta["mistral_ocr_used"]
    assert meta["fhir_generated"] and result["fhir_validation"]["is_valid"]
    assert [item["resource"]["resourceType"] for item in result["fhir_bundle"]["entry"]] == [
        "Patient", "Condition", "MedicationStatement", "Observation"
    ]


@pytest.mark.asyncio
async def test_image_ocr_handoff_preserves_text_and_obeys_output_flag(workflow, monkeypatch):
    read = AsyncMock(return_value=(NOTE, "local"))
    monkeypatch.setattr(workflow.local_processor, "read_text", read)
    result = await workflow.process_complete_workflow(
        document_bytes=b"synthetic", filename="report.png", use_mistral_ocr=False, generate_fhir=False
    )
    read.assert_awaited_once_with(b"synthetic", "report.png", False)
    assert result["text_extraction"]["extracted_text"] == NOTE
    assert not result["fhir_bundle"]
    assert not result["workflow_metadata"]["fhir_generated"]
    assert "fhir_generation" not in result["workflow_metadata"]["stages_completed"]


@pytest.mark.asyncio
async def test_workflow_error_handling(workflow):
    with pytest.raises(ValueError, match="Empty document"):
        await workflow.process_complete_workflow(document_bytes=b"", medical_text=NOTE)
    with pytest.raises(ValueError, match="legacy DOC"):
        await workflow.process_complete_workflow(document_bytes=b"legacy", filename="report.doc")
    with pytest.raises(ValueError, match="opt-in"):
        await workflow.process_complete_workflow(
            document_bytes=b"synthetic", filename="report.pdf", use_mistral_ocr=True
        )
