"""Opt-in policy shared by routing, OCR and monitoring."""

import os
from urllib.parse import urlsplit


def allow_cloud():
    return os.getenv("FHIRFLAME_ALLOW_CLOUD", "").lower() == "true"


def allow_ollama():
    url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return os.getenv("USE_REAL_OLLAMA", "false").lower() == "true" and (
        allow_cloud() or urlsplit(url).hostname in {"localhost", "127.0.0.1", "::1", "ollama"}
    )
