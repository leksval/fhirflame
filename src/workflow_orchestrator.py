"""
FhirFlame Workflow Orchestrator
Model-agnostic orchestrator that respects user preferences for OCR and LLM models
"""

import asyncio
import time
import os
import shutil
from typing import Dict, Any, Optional
from .file_processor import local_processor
from .codellama_processor import CodeLlamaProcessor
from .monitoring import monitor
from .policy import allow_cloud, allow_ollama
from .codellama_processor import assemble_result


class WorkflowOrchestrator:
    """Model-agnostic workflow orchestrator for medical document processing"""

    def __init__(self):
        self.local_processor = local_processor
        self.codellama_processor = CodeLlamaProcessor()

    @monitor.track_operation("complete_document_workflow")
    async def process_complete_workflow(
        self,
        document_bytes: Optional[bytes] = None,
        medical_text: Optional[str] = None,
        user_id: str = "workflow-user",
        filename: str = "medical_document",
        document_type: str = "clinical_note",
        use_mistral_ocr: bool = None,
        use_advanced_llm: bool = True,
        llm_model: str = "codellama",
        generate_fhir: bool = True,
    ) -> Dict[str, Any]:
        """
        Complete workflow: Document → OCR → Entity Extraction → FHIR Generation

        Args:
            document_bytes: Document content as bytes
            medical_text: Direct text input (alternative to document_bytes)
            user_id: User identifier for tracking
            filename: Original filename for metadata
            document_type: Type of medical document
            use_mistral_ocr: Whether to use Mistral OCR API vs local OCR
            use_advanced_llm: Whether to use advanced LLM processing
            llm_model: Which LLM model to use (currently supports 'codellama')
            generate_fhir: Whether to generate FHIR bundles
        """

        started = time.monotonic()
        if document_bytes is not None:
            if not document_bytes:
                raise ValueError("Empty document content")
            medical_text, method = await self.local_processor.read_text(
                document_bytes, filename, use_mistral_ocr
            )
        else:
            method = "direct_input"
        if not medical_text or not medical_text.strip():
            raise ValueError("Empty document content")
        result = await process_text(
            medical_text,
            document_type,
            True,
            generate_fhir,
            {"extraction_method": method},
            rules_only=not use_advanced_llm or llm_model in ("basic", "nlp_basic"),
        )
        bundle = result.get("fhir_bundle")
        stages = ["text_extraction", "entity_extraction"]
        if bundle:
            stages.extend(["fhir_generation", "fhir_validation"])
        return {
            "workflow_metadata": {
                "total_processing_time": time.monotonic() - started,
                "mistral_ocr_used": method == "mistral_api",
                "ocr_method": method,
                "llm_model": result["metadata"]["model_used"],
                "advanced_llm_used": result["metadata"]["model_used"] != "rules",
                "fhir_generated": bool(bundle),
                "stages_completed": stages,
                "user_id": user_id,
                "filename": filename,
                "document_type": document_type,
            },
            "text_extraction": {
                "extracted_text": medical_text,
                "full_text_length": len(medical_text),
                "extraction_method": method,
            },
            "medical_analysis": {
                **result["extraction_results"],
                "extracted_data": result["extracted_data"],
                "model_used": result["metadata"]["model_used"],
            },
            "fhir_bundle": bundle,
            "fhir_validation": result["fhir_validation"],
            "status": "no_output" if generate_fhir and not bundle else "success",
            "processing_mode": "integrated_workflow",
        }

    def get_workflow_status(self) -> Dict[str, Any]:
        """Report configured routes without serializing processor objects or credentials."""
        monitoring_status = monitor.get_monitoring_status()
        cloud_ocr = bool(self.local_processor.mistral_api_key) and allow_cloud()
        models = {
            "codellama": {"name": self.codellama_processor.model_name, "available": allow_ollama()},
            "huggingface": {"name": "Hugging Face", "available": allow_cloud() and bool(os.getenv("HF_TOKEN"))},
            "nlp_basic": {"name": "Rule-based extraction", "available": True},
        }
        return {
            "available_ocr_methods": {
                "mistral": {"name": "Mistral OCR", "available": cloud_ocr, "requires_api": True},
                "local": {"name": "Tesseract", "available": bool(shutil.which("tesseract")), "requires_api": False},
            },
            "available_llm_models": models,
            "mistral_api_key_configured": cloud_ocr,
            "monitoring_enabled": monitoring_status["langfuse_enabled"],
            "monitoring_status": monitoring_status,
            "default_configuration": {
                "ocr_method": "local",
                "llm_model": "codellama" if allow_ollama() else "nlp_basic",
                "generate_fhir": True,
            },
        }

    def get_available_models(self) -> Dict[str, Any]:
        """Get list of available models for UI dropdowns"""
        status = self.get_workflow_status()
        return {
            "ocr_methods": [
                {"value": key, "label": entry["name"], "available": entry["available"]}
                for key, entry in status["available_ocr_methods"].items()
            ],
            "llm_models": [
                {"value": "basic" if key == "nlp_basic" else key, "label": entry["name"], "available": entry["available"]}
                for key, entry in status["available_llm_models"].items() if key != "huggingface"
            ],
        }


async def process_text(
    text,
    kind="clinical_note",
    extract_entities=True,
    generate_fhir=False,
    source=None,
    *,
    rules_only=False,
):
    """Single document service for interactive, REST and standard MCP clients."""
    if not text or not text.strip():
        raise ValueError("Empty document content")
    start = time.monotonic()
    if rules_only or kind == "lab_report" or not extract_entities:
        return await asyncio.to_thread(
            assemble_result,
            text,
            kind,
            extract_entities,
            generate_fhir,
            source,
            "rules",
            None,
            None,
            start,
        )
    if not allow_cloud():
        return await CodeLlamaProcessor().process_document(text, kind, True, generate_fhir, source)

    from .enhanced_codellama_processor import EnhancedCodeLlamaProcessor

    try:
        # External providers may suggest extra facts. Never accept provider-built bundles.
        raw = await EnhancedCodeLlamaProcessor().process_document(
            text, kind, True, False, source_metadata=source
        )
        provider = raw.get("provider_metadata", {}).get("provider_used", "enhanced")
        metadata = raw.get("metadata", {})
        model = metadata.get("model_used", provider)
        suggestions = raw.get("extracted_data")
        if isinstance(suggestions, str):
            import json

            suggestions = json.loads(suggestions)
        if not suggestions or suggestions.get("error"):
            raise ValueError("Provider returned no candidates")
        if provider == "ollama":
            suggestions = suggestions.get("unreviewed_model_suggestions")
        fallback = metadata.get("fallback")
    except Exception as exc:
        model, suggestions, fallback = "rules", None, type(exc).__name__
    return await asyncio.to_thread(
        assemble_result, text, kind, True, generate_fhir, source, model, suggestions, fallback, start
    )


# Global workflow orchestrator instance
workflow_orchestrator = WorkflowOrchestrator()
