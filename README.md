---
title: FhirFlame - Medical AI Platform (MVP/Prototype)
emoji: 🔥
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: "Medical AI Data processing Tool"
tags:
- mcp-server-track
- agent-demo-track
- healthcare-demo
- fhir-prototype
- medical-ai-mvp
- technology-demonstration
- prototype
- mvp
- demo-only
- hackathon-submission
---

<p align="center">
  <img src="fhirflame_logo_450x150.svg" alt="FhirFlame" width="450" />
</p>

<p align="center">
  <strong>Medical AI platform for document processing, lab review and FHIR R4 exchange.</strong>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white" alt="Python 3.11" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-green" alt="License" /></a>
  <a href="https://www.hl7.org/fhir/"><img src="https://img.shields.io/badge/FHIR-R4-crimson" alt="FHIR R4" /></a>
  <a href="https://modelcontextprotocol.io/"><img src="https://img.shields.io/badge/MCP-compatible-black" alt="MCP" /></a>
  <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/docker-compose-2496ED?logo=docker&logoColor=white" alt="Docker" /></a>
  <a href="https://huggingface.co/spaces/grasant/fhirflame"><img src="https://img.shields.io/badge/demo-Hugging_Face_Spaces-orange?logo=huggingface&logoColor=white" alt="Live Demo" /></a>
  <a href="https://leksval.github.io/fhirflame/"><img src="https://img.shields.io/badge/docs-GitHub_Pages-blue?logo=github&logoColor=white" alt="Documentation" /></a>
</p>

---

> **Disclaimer -- Prototype / MVP Only**
>
> FhirFlame is a technology demonstration for development, testing, and educational purposes.
> It is **not** approved for clinical use, patient data, or production healthcare environments.
> Any real-world deployment requires independent regulatory evaluation, compliance review,
> and legal assessment.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [MCP Tools](#mcp-tools)
- [REST API](#rest-api)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Technology Stack](#technology-stack)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

FhirFlame is a **synthetic-data prototype**. The first tab turns typed laboratory reports into reviewed FHIR R4 collections. Use Python 3.11 for the pinned Google FHIR packages. Cloud models, GPUs and API keys are optional.

[Watch the one-minute walkthrough](https://leksval.github.io/fhirflame/#demo) or [inspect the saved lab review](https://leksval.github.io/fhirflame/#review).

## Key Features

- Compare a candidate with its original line, correct the comparator, value or unit, then approve or hold the row. The UI shows the saved decisions and source evidence separately from the FHIR download.
- Extract text from TXT, DOCX and digital PDFs. Image and scanned PDF input uses local Tesseract. Check the original file for transcription errors and missing lines. The highlight is in the extracted text.
- Explore conditions, reported medications, blood pressure and labs as **drafts**. Rules flag common negations, uncertainty, family history and past mentions. This is a deliberately limited English vocabulary. Ambiguous phrasing can be misclassified.
- Read DICOM metadata as Patient and ImagingStudy without inferring an interpretation.
- Call the same review and structural checks through Gradio, MCP stdio or the REST API.

## Architecture

```mermaid
flowchart LR
    File --> Reader[Embedded text or OCR]
    Reader --> Extract
    UI[Gradio] --> Extract
    MCP[MCP stdio] --> Extract
    REST[FastAPI] --> Extract
    Extract[Source-linked candidates] --> Review[Approve, edit or hold]
    Review --> Map[R4 collection]
    Map --> Validate[Structural checks]
    Validate --> Profile[Optional local profile check]
    Profile --> Download[Reviewed JSON and CSV]
```

The general text and file tabs can show drafts without review. Model suggestions are displayed separately and never used as reviewed facts. Only the lab review workflow produces the reviewed download. The review shows counts for recognized results, possible duplicates, missing or unsupported units and skipped rows. Detection is heuristic and can miss results. Check completeness before confirming.

## Quick Start

Start in the directory containing `app.py` and `requirements.txt`. Preserve any existing `.env`.

### Docker

```bash
docker build -t fhirflame .
docker run --rm -p 127.0.0.1:7860:7860 -e DB_BACKEND=sqlite fhirflame
```

For the optional multi-service stack, copy `.env.example` to `.env` and run `docker compose -f docker-compose.local.yml up -d --build`. This stack includes a large Ollama model download. Keep it on a development machine. Both Dockerfiles install Poppler and Tesseract and exclude local configuration at build time.

### Local Python

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux shells use source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

For scans install Tesseract, and for scanned PDFs also install Poppler on the executable search path.

### Try the review

1. Open [Gradio](http://localhost:7860) and choose **Lab review**. Extract the built-in synthetic report.
2. Approve sodium. On potassium, try **Fill mmol/L** to copy the unit suggested by sodium and chloride on lines 5 and 7. The field stays editable and the row stays pending. The sample has no explicit potassium unit, so hold that row. Approve chloride and glucose.
3. Check the name and completeness, confirm and prepare the download. Expect three Observations, one DiagnosticReport and one Patient. Held rows appear only in the review history.

Use **Ctrl + Enter** to approve and **Ctrl + Shift + Enter** to hold. On Mac use **Command** instead of **Ctrl**. The CSV lists the same approved measurements as the R4 collection and excludes the patient name and raw report.

### Unit suggestions

The app checks the current report for the same test with a consistent unit. If there is no such result, it can suggest a unit for sodium, potassium or chloride when both other tests within two lines on the same page use the same `mmol/L` or `mEq/L` unit. It cites the evidence beside the fill button. Conflicting evidence, held or unit-corrected supporting rows, and unsupported unit tokens block suggestions. No other reports or user histories are consulted.

Filling only edits the unit field. Verify it against the original before approving, or hold the row if unsure. The original source and missing-unit count stay unchanged. The review history records the original and the saved decision.

### Supported result formats

- Try `Na: 139 mmol/L   K: 4.2 mmol/L` or `Glucose [LOINC 2345-7]: <100 mg/dL`. The extractor accepts multiple labeled results on one line and recognizes Na, K, Cl and CRP. It preserves supplied codes without verifying them.
- Decimal commas such as `5,6` and scientific notation such as `1.2e3` are supported. Rewrite ambiguous numbers such as `1,200` with a decimal point and no thousands separator. The [unit list](src/lab_rows.py) is case-sensitive. Check the source and correct or hold rows with unsupported units.
- `Glucose: 126 mg/dL (High - Normal: 70-100)` carries the source flag and range as text. No thresholds are calculated. Editing the measurement removes its flag from both downloads. Changing the unit also removes the range. The originals stay in the review history.
- Use one synthetic patient per report. Conflicting labeled names or repeated identifiers with different values stop extraction. This check cannot establish identity. Exact repeats are omitted from drafts and require an independent decision in review.
- Both extraction and review return `coverage` and `unrecognized`. Skipped rows include the suspected omission, page, line and reason. Check the full text for other omissions. Only recognized rows enter the queue.

## MCP Tools

Launch `python mcp_stdio.py` from this directory using an MCP client with the virtual environment's Python executable. Standard output is reserved for MCP. Tool discovery exposes three tools.

| Tool | Inputs and output |
| --- | --- |
| `process_medical_document` | `document_content`, optional `document_type`, `extract_entities` and `generate_fhir`. Returns candidates and an optional draft. MCP defaults generation on. |
| `review_lab_report` | Original `document_content`, confirmed `patient` and ordered `decisions`. A successful response includes review history, validation and the approved collection. |
| `validate_fhir_bundle` | `fhir_bundle` and optional `fhir_version` (R4). Inspect `validation_results.is_valid` and the OperationOutcome. Transport success does not imply validity. |

## REST API

```bash
python -m uvicorn src.mcp_a2a_api:app --host 127.0.0.1 --port 8000
```

Open [the development API reference](http://127.0.0.1:8000/docs). Development mode accepts a test bearer value. Keep it isolated. The legacy `/mcp/tools/*` HTTP routes are REST adapters. Use the stdio entry point with a standard MCP client.

```bash
curl http://127.0.0.1:8000/api/v1/process-document \
  -H 'Authorization: Bearer synthetic-demo' -H 'Content-Type: application/json' \
  -d '{"document_content":"Sodium: 139 mmol/L","document_type":"lab_report","generate_fhir":false}'

curl http://127.0.0.1:8000/api/v1/review-lab \
  -H 'Authorization: Bearer synthetic-demo' -H 'Content-Type: application/json' \
  -d '{"document_content":"Sodium: 139 mmol/L","patient":"Alex Example","decisions":[{"line":1,"source":"Sodium: 139 mmol/L","action":"approve","value":"139","unit":"mmol/L","comparator":""}]}'
```

Send one decision for each row in `data.candidates.observations`. Keep its exact source and line. Use `hold` to exclude it or `approve` with the reviewed strings. Valid comparators are the empty string, `<`, `<=`, `>` and `>=`. At least one complete row must be approved. The server re-extracts from the supplied source. The caller is responsible for collecting actual reviewer decisions. There is no authenticated clinical sign-off or chart write.

POST `/api/v1/validate-fhir` accepts a JSON object with `fhir_bundle` and optional `fhir_version`. The [R4 parser](https://pypi.org/project/google-fhir-r4/) and selected [Bundle invariants](https://hl7.org/fhir/R4/bundle.html) check structure. The result does not certify clinical accuracy, terminology, privacy or regulatory compliance. Unsupported releases fail explicitly. Previous score and HIPAA flags have been removed.

## Configuration

| Setting | Meaning |
| --- | --- |
| `DB_BACKEND=sqlite` | Use a local job database. Use synthetic data even in local mode. |
| `FHIRFLAME_ALLOW_CLOUD=false` | Default. Remote processing and tracing require explicit opt-in. The lab tab uses local extraction. |
| `USE_REAL_OLLAMA=true` | Enable local Ollama suggestions for general text. Configure `OLLAMA_BASE_URL` and `OLLAMA_MODEL`. |
| `MISTRAL_API_KEY` | With cloud opt-in, enable the optional OCR checkbox in Document Upload. |
| `HF_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `MODAL_ENDPOINT_URL` | Optional external providers for general text when enabled. |
| `DISABLE_LANGFUSE=true` | Keep remote tracing off even in cloud mode. |
| `FHIRFLAME_VALIDATOR_URL`, `FHIRFLAME_BUNDLE_PROFILE` | Set both to require a local R4 server's [Bundle $validate operation](https://hl7.org/fhir/R4/resource-operation-validate.html). Use a loopback base URL or the Docker hostname `fhir-validator`, and the canonical profile URL with its version. |

Profile checks are optional unless configured. Preload the receiving guide on the local server and configure its own offline terminology policy. Unavailable checks, malformed responses and error or fatal issues block reviewed export. Standalone resources receive structural checks only. Profiles and terminology are separate from base parsing.

## Project Structure

- [Extraction and review](src/review.py) and [Gradio controls](src/review_ui.py)
- [Shared pipeline](src/workflow_orchestrator.py) and [R4 validation](src/fhir_validator.py)
- [MCP tools](src/fhirflame_mcp_server.py) and [REST API](src/mcp_a2a_api.py)
- [Synthetic test suite](tests/test_review.py) and [assessment diagnostics](docs/assessment.py)

## Testing

Run the offline checks in a fresh shell with dotenv loading disabled. The other demo scripts may require external services, credentials or GPUs.

```powershell
$env:PYTHON_DOTENV_DISABLED="1"
$env:DISABLE_LANGFUSE="true"
$env:USE_REAL_OLLAMA="false"
python -m pytest --asyncio-mode=auto tests/test_mcp_server_tdd.py tests/test_fhir_validation_tdd.py tests/test_local_processor.py tests/test_review.py tests/test_rate_limiter.py tests/test_lab_rows.py tests/test_result_views.py tests/test_site_example.py tests/test_integrated_workflow.py tests/test_processing_queue.py
python docs/assessment.py --r4
python docs/lab_benchmark.py --check
```

The [regression workflow](https://github.com/leksval/fhirflame/actions/workflows/review.yml) runs the focused tests and benchmark on pushes and pull requests. The [lab benchmark](docs/lab_benchmark.py) checks 30 generated text reports and 120 rows across three template styles. It compares test name, comparator, value and unit before review, including repeated analytes and 15 intentionally missing units. This is a regression check for the supported patterns. It does not measure clinical accuracy, OCR quality or performance on new layouts.

## Technology Stack

Python, FastAPI, Gradio, Google FHIR R4 protobufs, the MCP Python SDK, pydicom, PyPDF2, Tesseract, SQLite and optional PostgreSQL.

## Contributing

Contributions are welcome. To get started:

```bash
git clone https://github.com/leksval/fhirflame.git
cd fhirflame
pip install -r requirements.txt
python -m pytest --asyncio-mode=auto tests/test_review.py
```

1. Fork the repository and create a feature branch.
2. Make your changes and ensure all tests pass.
3. Submit a pull request with a clear description of the change.

---

## License

This project is licensed under the [Apache License 2.0](LICENSE).
