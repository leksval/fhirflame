"""Typed tool handlers shared by REST and MCP stdio."""

import asyncio
import json

from pydantic import BaseModel, ConfigDict, Field

from .fhir_validator import FhirValidator
from .review import Decision, review_lab
from .workflow_orchestrator import process_text


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_content: str = Field(min_length=1)
    document_type: str = "clinical_note"
    extract_entities: bool = True
    generate_fhir: bool = True


class Validation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fhir_bundle: dict
    fhir_version: str = "R4"
    validation_level: str = "standard"


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_content: str = Field(min_length=1)
    patient: str
    decisions: list[Decision]


TOOLS = {
    "process_medical_document": (Document, "Extract candidates and an optional draft R4 collection."),
    "validate_fhir_bundle": (Validation, "Check R4 structure and selected bundle invariants."),
    "review_lab_report": (
        Review,
        "Build an R4 collection from explicit decisions on all extracted lab rows.",
    ),
}


class FhirFlameMCPServer:
    tools = list(TOOLS)

    def get_tool(self, name):
        model, description = TOOLS[name]
        schema = model.model_json_schema()
        return {
            "name": name,
            "description": description,
            "inputSchema": schema,
            "parameters": {
                k: {**v, "required": k in schema.get("required", [])}
                for k, v in schema["properties"].items()
            },
        }

    def get_tools(self):
        return [self.get_tool(name) for name in self.tools]

    async def call_tool(self, name, arguments):
        if name not in TOOLS:
            raise ValueError("Unknown tool")
        try:
            if name == "process_medical_document":
                if not str(arguments.get("document_content", "")).strip():
                    raise ValueError("Empty document content")
                req = Document.model_validate(arguments)
                result = await process_text(
                    req.document_content, req.document_type, req.extract_entities, req.generate_fhir
                )
                return {
                    "success": True,
                    **result,
                    "processing_metadata": result["metadata"],
                    "entities_extracted": req.extract_entities,
                    "candidates": json.loads(result["extracted_data"]),
                }
            if name == "review_lab_report":
                req = Review.model_validate(arguments)
                return await asyncio.to_thread(
                    review_lab, req.document_content, req.decisions, req.patient
                )
            req = Validation.model_validate(arguments)
            validator = FhirValidator(req.validation_level, req.fhir_version)
            result = await asyncio.to_thread(validator.validate_bundle, req.fhir_bundle)
            return {"success": True, "validation_results": result, "validation_errors": result["errors"]}
        except ValueError as exc:
            return {"success": False, "error": str(exc)}

    async def run_server(self, *, stdout=None):
        from mcp.server import Server
        from mcp.server.stdio import stdio_server
        from mcp.types import TextContent, Tool

        server = Server("fhirflame")

        @server.list_tools()
        async def list_tools():
            return [
                Tool(name=item["name"], description=item["description"], inputSchema=item["inputSchema"])
                for item in self.get_tools()
            ]

        @server.call_tool()
        async def call_tool(name, arguments):
            result = await self.call_tool(name, arguments)
            return [TextContent(type="text", text=json.dumps(result))]

        async with stdio_server(stdout=stdout) as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())
