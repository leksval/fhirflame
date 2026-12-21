"""Test the REST tool adapter without a running server or external credentials."""

import json

from fastapi.testclient import TestClient

from src.mcp_a2a_api import app, verify_token


def test_mcp_process_medical_document(monkeypatch):
    monkeypatch.setenv("USE_REAL_OLLAMA", "false")
    monkeypatch.setenv("FHIRFLAME_ALLOW_CLOUD", "false")
    monkeypatch.setitem(app.dependency_overrides, verify_token, lambda: "synthetic-adapter")
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "healthy"
        tools = client.get("/mcp/tools/list").json()["tools"]
        assert {tool["name"] for tool in tools} == {
            "process_medical_document", "validate_fhir_bundle", "review_lab_report"
        }
        request = {
            "name": "process_medical_document",
            "arguments": {
                "document_content": "Patient: Alex Example\nGlucose: 97 mg/dL",
                "document_type": "lab_report",
                "generate_fhir": True,
            },
        }
        response = client.post("/mcp/tools/call", json=request)
        assert response.status_code == 200 and not response.json()["isError"]
        payload = json.loads(response.json()["content"][0]["text"])
        assert payload["fhir_validation"]["is_valid"]
        assert payload["candidates"]["observations"][0]["unit"] == "mg/dL"
        request["arguments"]["document_content"] = " "
        assert client.post("/mcp/tools/call", json=request).json()["isError"]
