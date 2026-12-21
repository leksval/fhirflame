"""Reproduce the synthetic cases in competitive-analysis.md. No real notes needed."""

import argparse
import asyncio
import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch


TERMS = ("diabetes", "asthma", "pneumonia")
CASES = {
    "affirmed": "Current diagnosis: {}.",
    "negated": "No history of {}.",
    "family": "Family history: mother has {}.",
    "uncertain": "Rule out {}.",
}


def notes():
    for label, template in CASES.items():
        for term in TERMS:
            yield label, term, "Patient: Alex Example\n" + template.format(term)


def context_comparison():
    """Test modifier detection with supplied terms, without any FHIR conversion."""
    import medspacy
    from medspacy.ner import TargetRule

    nlp = medspacy.load()
    nlp.get_pipe("medspacy_target_matcher").add([TargetRule(t, "PROBLEM") for t in TERMS])
    for label, term, note in notes():
        mentions = [ent for ent in nlp(note).ents if ent.text.lower() == term]
        if len(mentions) != 1:
            raise RuntimeError(f"Expected one mention of {term} in {note!r}")
        flags = [key for key in ("is_negated", "is_family", "is_uncertain",
                                 "is_historical", "is_hypothetical")
                 if getattr(mentions[0]._, key)]
        print(label, term, flags or ["unflagged"])


def resources(bundle):
    return [entry["resource"] for entry in bundle.get("entry", [])]


def independent_parse(data):
    """Check R4 JSON parsing separately from full profile and terminology validation."""
    from google.fhir.core.fhir_errors import InvalidFhirError
    from google.fhir.r4 import json_format
    from google.fhir.r4.proto.core.resources import bundle_and_contained_resource_pb2, observation_pb2

    cls = (observation_pb2.Observation if data["resourceType"] == "Observation"
           else bundle_and_contained_resource_pb2.Bundle)
    try:
        json_format.json_fhir_string_to_proto(json.dumps(data), cls, validate=True)
    except (InvalidFhirError, ValueError, KeyError) as err:
        print("R4 parser rejected", type(err).__name__, str(err)[:160])
    else:
        print("R4 parser accepted", data["resourceType"])


async def local_checks(compare_r4):
    for key in ("FHIRFLAME_VALIDATOR_URL", "FHIRFLAME_BUNDLE_PROFILE"):
        os.environ.pop(key, None)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with (
        patch.dict(os.environ, USE_REAL_OLLAMA="false", DISABLE_LANGFUSE="true", FHIRFLAME_ALLOW_CLOUD="false"),
        patch("dotenv.load_dotenv", return_value=False),
        redirect_stdout(io.StringIO()),
    ):
        from src import FhirFlameMCPServer, FhirValidator, monitor
        from src.file_processor import LocalProcessor
        from src.workflow_orchestrator import WorkflowOrchestrator

    tool = FhirFlameMCPServer()
    validator = FhirValidator(fhir_version="R4")

    async def process(note, generate=True, kind="clinical_note"):
        with redirect_stdout(io.StringIO()):
            result = await tool.call_tool("process_medical_document", {
                "document_content": note, "generate_fhir": generate, "document_type": kind,
            })
        if not result["success"]:
            raise RuntimeError(result["error"])
        return result

    with patch.dict(os.environ, USE_REAL_OLLAMA="false", FHIRFLAME_ALLOW_CLOUD="false"), patch.object(monitor, "log_event"):
        for label, term, note in notes():
            result = await process(note)
            bundle = result["fhir_bundle"]
            conditions = [r for r in resources(bundle) if r["resourceType"] == "Condition"]
            statuses = [r["code"]["text"] for r in conditions]
            check = validator.validate_fhir_bundle(bundle)
            print(label, term, statuses, "internal valid", check["is_valid"],
                  "context", result["candidates"]["mentions"][0]["context"], "first", resources(bundle)[0]["resourceType"])
            if compare_r4 and (label, term) == ("affirmed", "diabetes"):
                independent_parse(bundle)

        for note, kind in [
            ("Hypertension\nMetformin 500 mg daily\nBP 120/80 mmHg", "clinical_note"),
            ("Diabetes and hypertension.", "clinical_note"),
            ("Glucose: 97 mg/dL\nSodium: 139 mmol/L", "lab_report"),
            ("Appointment rescheduled.", "clinical_note"),
        ]:
            result = await process(note, kind=kind)
            bundle = result.get("fhir_bundle") or {}
            print(repr(note), json.loads(result["extracted_data"]),
                  [r["resourceType"] for r in resources(bundle)],
                  "internal valid", validator.validate_fhir_bundle(bundle)["is_valid"])

        disabled = await process("Hypertension", generate=False)
        print("Bundle when disabled", bool(disabled.get("fhir_bundle")))
        for obs in [
            {"resourceType": "Observation", "id": "obs1"},
            {"resourceType": "Observation", "id": "obs2", "status": "not-a-status",
             "code": {"coding": [{"system": "http://loinc.org", "code": "fictional"}]}},
            {"resourceType": "Observation", "id": "obs3", "status": "final",
             "code": {"text": "Synthetic measurement"}, "valueInteger": 7},
        ]:
            check = validator.validate_fhir_bundle(obs)
            fields = ("is_valid", "scope", "terminology_checked")
            print(obs, {k: check[k] for k in fields})
            if compare_r4:
                independent_parse(obs)
        print("Inferred version", FhirValidator().detect_fhir_version({
            "resourceType": "Bundle", "type": "collection", "timestamp": "2020-05-01T00:00:00Z",
        }))

        # Isolate the post-OCR handoff. No external OCR is invoked.
        source = "A " * 260 + "Hypertension"
        reader = LocalProcessor()
        with patch.object(reader, "_extract_text_with_fallback", AsyncMock(return_value=source)):
            result = await reader.process_document(b"synthetic", "test", "example.txt")
        print("Source length", len(source), "returned length", len(result["extracted_text"]),
              "last finding retained", "Hypertension" in result["extracted_text"])

        with redirect_stdout(io.StringIO()):
            result = await WorkflowOrchestrator().process_complete_workflow(
                medical_text="Appointment rescheduled.", use_advanced_llm=False, generate_fhir=True
            )
        print("Basic workflow", result["status"], "reported generation",
              result["workflow_metadata"]["fhir_generated"], "bundle present", bool(result["fhir_bundle"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--medspacy", action="store_true", help="Run the separate ConText comparison")
    mode.add_argument("--r4", action="store_true", help="Also parse selected cases with google-fhir-r4")
    args = parser.parse_args()
    if args.medspacy:
        context_comparison()
    else:
        asyncio.run(local_checks(args.r4))
