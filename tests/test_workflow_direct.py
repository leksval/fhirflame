"""Digital PDFs should take the local text path without any OCR calls."""

from io import BytesIO

import pytest
from PyPDF2 import PdfWriter
from PyPDF2.generic import DecodedStreamObject, DictionaryObject, NameObject

from src.workflow_orchestrator import WorkflowOrchestrator


@pytest.mark.asyncio
async def test_workflow(monkeypatch):
    monkeypatch.setenv("FHIRFLAME_ALLOW_CLOUD", "false")
    writer = PdfWriter()
    writer.add_blank_page(width=320, height=280)
    page = writer.pages[0]
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 14 Tf 40 170 Td (Glucose: 97 mg/dL) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    pdf = BytesIO()
    writer.write(pdf)
    workflow = WorkflowOrchestrator()
    result = await workflow.process_complete_workflow(
        document_bytes=pdf.getvalue(), filename="test.pdf", document_type="lab_report",
        use_mistral_ocr=False, generate_fhir=False
    )
    assert result["text_extraction"]["extracted_text"].strip() == "[PAGE 1]\nGlucose: 97 mg/dL"
    assert result["medical_analysis"]["entities_found"] == 1
    assert not result["fhir_bundle"] and not result["workflow_metadata"]["mistral_ocr_used"]
    with pytest.raises(ValueError, match="opt-in"):
        await workflow.process_complete_workflow(
            document_bytes=pdf.getvalue(), filename="test.pdf", use_mistral_ocr=True
        )
