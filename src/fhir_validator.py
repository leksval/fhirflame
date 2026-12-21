"""R4 structural validation. Profile and terminology checks are separate concerns."""

import json
import os
from urllib.parse import urlsplit

import httpx
from typing import List
from pydantic import BaseModel, Field, field_validator


class ExtractedMedicalData(BaseModel):
    """Pydantic model for extracted medical data validation"""

    patient: str = Field(description="Patient information extracted from text")
    conditions: List[str] = Field(default_factory=list, description="Medical conditions found")
    medications: List[str] = Field(default_factory=list, description="Medications found")
    confidence_score: float = Field(ge=0.0, le=1.0, description="Confidence score for extraction")

    @field_validator("confidence_score")
    @classmethod
    def validate_confidence(cls, v):
        return min(max(v, 0.0), 1.0)


class ProcessingMetadata(BaseModel):
    """Pydantic model for processing metadata validation"""

    processing_time_ms: float = Field(ge=0.0, description="Processing time in milliseconds")
    model_version: str = Field(description="AI model version used")
    confidence_score: float = Field(ge=0.0, le=1.0, description="Overall confidence score")
    gpu_utilization: float = Field(ge=0.0, le=100.0, description="GPU utilization percentage")
    memory_usage_mb: float = Field(ge=0.0, description="Memory usage in MB")


def _references(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "reference" and isinstance(value, str):
                yield value
            else:
                yield from _references(value)
    elif isinstance(node, list):
        for value in node:
            yield from _references(value)


def _bundle_checks(bundle, error):
    entries = bundle.get("entry", [])
    kind = bundle.get("type")
    if kind == "document":
        identifier = bundle.get("identifier", {})
        if not (identifier.get("system") and identifier.get("value")):
            error("Bundle.identifier", "Document needs an identifier system and value.")
        if not bundle.get("timestamp"):
            error("Bundle.timestamp", "Document needs an assembly time.")
        if not entries or entries[0].get("resource", {}).get("resourceType") != "Composition":
            error("Bundle.entry[0]", "Document must start with Composition.")
    if "total" in bundle and kind not in ("searchset", "history"):
        error("Bundle.total", "Only history and search results can include a total.")
    urls = set()
    for i, entry in enumerate(entries):
        path = f"Bundle.entry[{i}]"
        url = entry.get("fullUrl")
        if url:
            version = entry.get("resource", {}).get("meta", {}).get("versionId")
            key = (url, version)
            if key in urls and kind != "history":
                error(path + ".fullUrl", "Duplicate entry URL and version.")
            urls.add(key)
            if "/_history/" in url:
                error(path + ".fullUrl", "Version-specific fullUrl.")
        if kind in ("document", "collection", "message"):
            if not entry.get("resource"):
                error(path, "Missing entry resource.")
            if not url:
                error(path + ".fullUrl", "Missing entry fullUrl.")
            if any(k in entry for k in ("request", "response", "search")):
                error(path, "Unexpected request, response or search metadata.")
    targets = {url for url, _ in urls}
    for ref in _references(entries):
        if ref.startswith("urn:uuid:") and ref not in targets:
            error("Bundle.entry", "Unresolved internal UUID reference.")


def _check_profile(bundle, base, profile):
    """Call only an operator-configured local R4 server, with no proxy or redirect."""
    if not base or not profile:
        raise ValueError("Both R4 validator URL and Bundle profile are required.")
    url = urlsplit(base)
    if (
        url.scheme not in ("http", "https")
        or url.hostname not in {"localhost", "127.0.0.1", "::1", "fhir-validator"}
        or url.query
        or url.fragment
    ):
        raise ValueError("Use a local R4 validation server.")
    response = httpx.post(
        base.rstrip("/") + "/Bundle/$validate",
        params={"profile": profile},
        headers={"Accept": "application/fhir+json", "Content-Type": "application/fhir+json"},
        json=bundle,
        trust_env=False,
        follow_redirects=False,
        timeout=15,
    )
    response.raise_for_status()
    outcome = response.json()
    issues = outcome.get("issue") if isinstance(outcome, dict) else None
    if (
        not isinstance(issues, list)
        or not issues
        or outcome.get("resourceType") != "OperationOutcome"
        or any(
            not isinstance(i, dict)
            or not i.get("code")
            or i.get("severity") not in ("information", "warning", "error", "fatal")
            for i in issues
        )
    ):
        raise ValueError("Invalid validation response.")
    return issues


class FHIRValidator:
    """Parse with Google R4 protobuf definitions and enforce bundle invariants."""

    def __init__(self, validation_level="standard", fhir_version="R4"):
        self.fhir_version = fhir_version
        self.validation_level = validation_level

    def detect_fhir_version(self, fhir_data):
        # Shared properties such as timestamp do not identify a release.
        return self.fhir_version

    def validate_fhir_bundle(self, fhir_data, filename=None, *, validation_level=None):
        issues = []
        name = None
        engine = None

        def error(path, detail):
            issues.append(
                {"severity": "error", "code": "invalid", "diagnostics": detail, "expression": [path]}
            )

        if self.fhir_version != "R4":
            error("Resource", "Only explicit R4 validation is supported.")
        elif not isinstance(fhir_data, dict) or not isinstance(fhir_data.get("resourceType"), str):
            error("Resource", "Expected an object with resourceType.")
        else:
            name = fhir_data["resourceType"]
            try:
                from google.fhir.r4 import json_format
                from google.fhir.r4.proto.core.resources.bundle_and_contained_resource_pb2 import (
                    ContainedResource,
                )
                from google.protobuf.message_factory import MessageFactory
            except ImportError:
                engine = None
                error("Resource", "R4 parser unavailable. Install google-fhir-r4==0.11.0.")
            else:
                engine = "google-fhir-r4"
                descriptor = next(
                    (
                        f.message_type
                        for f in ContainedResource.DESCRIPTOR.fields
                        if f.message_type.name == name
                    ),
                    None,
                )
                if descriptor is None:
                    error("Resource.resourceType", "Unknown R4 resource type.")
                else:
                    try:
                        cls = MessageFactory().GetPrototype(descriptor)
                        json_format.json_fhir_string_to_proto(
                            json.dumps(fhir_data, allow_nan=False), cls, validate=True
                        )
                        if name == "Bundle":
                            _bundle_checks(fhir_data, error)
                    except Exception as exc:
                        error(name, str(exc)[:400] or "Malformed R4 data.")
        base = os.getenv("FHIRFLAME_VALIDATOR_URL")
        profile = os.getenv("FHIRFLAME_BUNDLE_PROFILE")
        checked = False
        if not issues and name == "Bundle" and (base or profile):
            try:
                issues.extend(_check_profile(fhir_data, base, profile))
                checked = True
            except (httpx.HTTPError, ValueError):
                error("Bundle", "Configured profile check failed or unavailable. Export blocked.")
        errors = [
            i.get("diagnostics") or i["code"] for i in issues if i["severity"] in ("error", "fatal")
        ]
        outcome = {
            "resourceType": "OperationOutcome",
            "issue": issues
            or [
                {
                    "severity": "information",
                    "code": "informational",
                    "diagnostics": "R4 structural checks passed. Profiles and terminology unchecked.",
                }
            ],
        }
        return {
            "is_valid": not errors,
            "fhir_version": self.fhir_version,
            "validation_level": validation_level or self.validation_level,
            "engine": engine,
            "scope": "R4 structure, selected bundle invariants and configured profile"
            if checked
            else "R4 structure and selected bundle invariants",
            "profiles_checked": checked,
            "bundle_profile": profile if checked else None,
            "terminology_checked": False,
            "errors": errors,
            "operation_outcome": outcome,
        }

    def validate_bundle(self, fhir_bundle, validation_level=None):
        return self.validate_fhir_bundle(fhir_bundle, validation_level=validation_level)

    async def validate_bundle_async(self, fhir_bundle, validation_level=None):
        return self.validate_bundle(fhir_bundle, validation_level)

    def generate_fhir_bundle(self, extracted_data, version="R4"):
        from .review import build_bundle

        if version != "R4" or self.fhir_version != "R4":
            raise ValueError("Only R4 generation is supported.")
        return build_bundle(extracted_data)


FhirValidator = FHIRValidator
