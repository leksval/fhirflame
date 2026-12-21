"""R4 structural acceptance and rejection, using the independent parser."""

from unittest.mock import patch

import pytest

from src.fhir_validator import FhirValidator
from src.review import build_bundle, extract


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"resourceType": "InvalidType", "id": "test"},
        {"resourceType": "Observation", "id": "obs"},
        {"resourceType": "Observation", "status": "final"},
        {"resourceType": "Observation", "status": "not-a-status", "code": {"text": "Test"}},
        {
            "resourceType": "Bundle",
            "type": "document",
            "entry": [{"resource": {"resourceType": "Patient"}}],
        },
        {"resourceType": "Bundle", "type": "collection", "_fhirflame_metadata": {"verified": True}},
        {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [
                {"fullUrl": "urn:uuid:missing", "resource": {"resourceType": "Observation", "id": "obs"}}
            ],
        },
    ],
)
def test_bad_structure_has_actionable_issues(data):
    result = FhirValidator().validate_bundle(data)
    assert not result["is_valid"]
    assert result["errors"]
    issue = result["operation_outcome"]["issue"][0]
    assert issue["severity"] == "error" and issue["expression"]


def test_minimal_observation_and_scope():
    result = FhirValidator().validate_bundle(
        {
            "resourceType": "Observation",
            "status": "final",
            "code": {"text": "Synthetic measurement"},
            "valueInteger": 7,
        }
    )
    assert result["is_valid"] and result["engine"] == "google-fhir-r4"
    assert result["errors"] == []
    assert not result["terminology_checked"] and not result["profiles_checked"]
    assert {"hipaa_compliant", "compliance_score"}.isdisjoint(result)


def test_version_and_reference_resolution():
    validator = FhirValidator()
    bundle = build_bundle(extract("Patient: Alex Example\nHypertension"))
    bundle["timestamp"] = "2024-01-01T00:00:00Z"
    assert validator.detect_fhir_version(bundle) == "R4"
    assert validator.validate_bundle(bundle)["is_valid"]
    assert not FhirValidator(fhir_version="R5").validate_bundle(bundle)["is_valid"]
    bundle["entry"][1]["resource"]["subject"]["reference"] = "urn:uuid:missing"
    assert not validator.validate_bundle(bundle)["is_valid"]


def test_missing_parser_fails_closed():
    with patch.dict("sys.modules", {"google.fhir.r4": None}):
        result = FhirValidator().validate_bundle({"resourceType": "Patient"})
    assert not result["is_valid"] and result["engine"] is None


@pytest.mark.parametrize(
    "severity, valid", [("fatal", False), ("error", False), ("warning", True), ("information", True)]
)
def test_configured_profile_checks_operation_outcome(monkeypatch, severity, valid):
    import httpx

    monkeypatch.setenv("FHIRFLAME_VALIDATOR_URL", "http://localhost:9090/fhir")
    monkeypatch.setenv("FHIRFLAME_BUNDLE_PROFILE", "https://example.org/profile|1.0")
    bundle = build_bundle(extract("Patient: Alex Example"))
    outcome = {
        "resourceType": "OperationOutcome",
        "issue": [{"severity": severity, "code": "informational"}],
    }
    with patch(
        "src.fhir_validator.httpx.post",
        return_value=httpx.Response(
            200, json=outcome, request=httpx.Request("POST", "http://localhost")
        ),
    ) as post:
        result = FhirValidator().validate_bundle(bundle)
        assert post.call_args.args[0].endswith("/Bundle/$validate")
        assert post.call_args.kwargs["params"]["profile"].endswith("|1.0")
        assert result["profiles_checked"] and result["is_valid"] == valid


def test_unavailable_profile_blocks_export(monkeypatch):
    import httpx
    from src.review import review_lab

    monkeypatch.setenv("FHIRFLAME_VALIDATOR_URL", "http://localhost:9090/fhir")
    monkeypatch.setenv("FHIRFLAME_BUNDLE_PROFILE", "https://example.org/profile|1.0")
    text = "Sodium: 140 mmol/L"
    with patch("src.fhir_validator.httpx.post", side_effect=httpx.ConnectError("unavailable")):
        result = review_lab(
            text,
            [{"source": text, "line": 1, "action": "approve", "value": "140", "unit": "mmol/L"}],
            "Alex Example",
        )
    assert result["fhir_bundle"] is None
    assert not result["validation"]["profiles_checked"] and not result["success"]
