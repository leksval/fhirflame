"""Exercise actual local inputs instead of fake fallback documents."""

from io import BytesIO
from unittest.mock import AsyncMock, Mock

from docx import Document
import pytest

from src.file_processor import LocalProcessor
from src.fhir_validator import FhirValidator
from src.dicom_processor import DICOMProcessor


@pytest.mark.asyncio
async def test_long_text_no_cloud(monkeypatch):
    monkeypatch.setenv("FHIRFLAME_ALLOW_CLOUD", "false")
    monkeypatch.setenv("USE_MISTRAL_FALLBACK", "true")
    monkeypatch.setenv("MISTRAL_API_KEY", "synthetic")
    reader = LocalProcessor()
    mock = AsyncMock()
    monkeypatch.setattr(reader, "_extract_with_mistral", mock)
    text = "Patient: Alex Example\n" + "A " * 260 + "\nHypertension"
    result = await reader.process_document(text.encode(), "synthetic", "example.txt")
    assert result["extracted_text"] == text
    assert result["fhir_bundle"]["entry"][-1]["resource"]["resourceType"] == "Condition"
    with pytest.raises(ValueError, match="opt-in"):
        await reader.read_text(b"synthetic", "scan.png", True)
    mock.assert_not_called()


@pytest.mark.asyncio
async def test_pdf_extracts_each_page_and_only_ocrs_empty_pages(monkeypatch):
    import src.file_processor as fp
    import pytesseract

    pdf = Mock()
    first, second = Mock(), Mock()
    first.extract_text.return_value = "Glucose: 97 mg/dL"
    second.extract_text.return_value = ""
    pdf.pages = [first, second]
    render = Mock(return_value=["page two"])
    monkeypatch.setattr(fp.PyPDF2, "PdfReader", lambda stream: pdf)
    monkeypatch.setattr(fp, "convert_from_bytes", render)
    monkeypatch.setattr(pytesseract, "image_to_string", lambda image: "Sodium: 139 mmol/L")
    text, method = await LocalProcessor().read_text(b"synthetic", "test.pdf")
    assert text == "[PAGE 1]\nGlucose: 97 mg/dL\n[PAGE 2]\nSodium: 139 mmol/L"
    assert method == "local"
    render.assert_called_once_with(b"synthetic", dpi=250, first_page=2, last_page=2)


@pytest.mark.asyncio
async def test_docx_table():
    document = Document()
    document.add_paragraph("Patient: Alex Example")
    table = document.add_table(rows=1, cols=3)
    for cell, value in zip(table.rows[0].cells, ("Sodium", "139", "mmol/L")):
        cell.text = value
    content = BytesIO()
    document.save(content)
    result = await LocalProcessor().process_document(content.getvalue(), "test", "example.docx")
    assert result["extracted_text"].endswith("Sodium 139 mmol/L")
    assert result["fhir_validation"]["is_valid"]


@pytest.mark.asyncio
async def test_missing_ocr_tools_give_an_actionable_message(monkeypatch):
    from pdf2image.exceptions import PDFInfoNotInstalledError
    from pytesseract import TesseractNotFoundError

    reader = LocalProcessor()
    for error, name in [(TesseractNotFoundError(), "Tesseract"), (PDFInfoNotInstalledError(), "Poppler")]:
        monkeypatch.setattr(reader, "_read_local", Mock(side_effect=error))
        with pytest.raises(ValueError, match=name):
            await reader.read_text(b"scan", "synthetic.pdf")


@pytest.mark.asyncio
async def test_empty_file():
    with pytest.raises(ValueError, match="readable"):
        await LocalProcessor().read_text(b"", "empty.txt")


def test_dicom_contains_only_metadata():
    bundle = DICOMProcessor()._create_fhir_bundle(
        {"name": "Alex Example", "id": "test", "birth_date": "", "sex": ""},
        {"description": "Test", "date": "20240101", "modality": "CT"},
    )
    assert [r["resource"]["resourceType"] for r in bundle["entry"]] == ["Patient", "ImagingStudy"]
    assert FhirValidator().validate_bundle(bundle)["is_valid"]
