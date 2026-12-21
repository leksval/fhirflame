"""Source-backed extraction with optional Ollama suggestions."""

import sys
import asyncio
import json
import time
import os
import httpx
from typing import Dict, Any
from dotenv import load_dotenv
from .policy import allow_ollama
from .review import extract, build_bundle
from .fhir_validator import FhirValidator

# Load environment configuration
load_dotenv()

class CodeLlamaProcessor:
    """Produce drafts without claiming to measure the model server hardware."""
    
    def __init__(self):
        """Initialize CodeLlama processor with environment-driven configuration"""
        # Load configuration from .env
        self.use_real_ollama = allow_ollama()
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model_name = os.getenv("OLLAMA_MODEL", "codellama:13b-instruct")
        self.max_tokens = int(os.getenv("MAX_TOKENS", "2048"))
        self.temperature = float(os.getenv("TEMPERATURE", "0.1"))
        self.top_p = float(os.getenv("TOP_P", "0.9"))
        self.timeout = int(os.getenv("PROCESSING_TIMEOUT_SECONDS", "300"))
        
    async def process_document(self, medical_text: str, document_type="clinical_note",
                               extract_entities=True, generate_fhir=False, source_metadata=None):
        started = time.monotonic()
        model, suggestions, fallback = "rules", None, None
        if self.use_real_ollama and extract_entities and document_type != "lab_report":
            try:
                response = await self._process_with_real_ollama(medical_text, document_type)
                if response.get("processing_mode") == "real_ollama":
                    model, suggestions = self.model_name, response["extracted_data"]
                else:
                    fallback = "Unusable model response"
            except Exception as exc:
                fallback = type(exc).__name__
        return await asyncio.to_thread(assemble_result, medical_text, document_type, extract_entities, generate_fhir,
                               source_metadata, model, suggestions, fallback, started)

    async def process_medical_text_codellama(self, medical_text: str) -> Dict[str, Any]:
        """Legacy method - use process_document instead"""
        result = await self.process_document(medical_text)
        return {
            "success": True,
            "model_used": result["metadata"]["model_used"],
            "gpu_used": result["metadata"]["gpu_used"],
            "vram_used": result["metadata"]["vram_used"],
            "processing_time": result["metadata"]["processing_time"],
            "extracted_data": result["extracted_data"]
        }
    
    def get_memory_info(self) -> Dict[str, Any]:
        """The HTTP provider does not expose per-document VRAM usage."""
        return {"total_vram": None, "allocated_vram": None, "available_vram": None,
                "memory_efficient": None}

    async def _process_with_real_ollama(self, medical_text: str, document_type: str) -> Dict[str, Any]:
        """🚀 REAL OLLAMA PROCESSING - This is the breakthrough!"""
        from .monitoring import monitor
        
        # Use centralized AI processing monitoring
        with monitor.trace_ai_processing(
            model=self.model_name,
            text_length=len(medical_text),
            temperature=self.temperature,
            max_tokens=self.max_tokens
        ) as trace:
            
            # Validate input text before processing
            if not medical_text or len(medical_text.strip()) < 10:
                # Return structure consistent with successful processing
                extracted_data = {
                    "patient_info": "No data available",
                    "conditions": [],
                    "medications": [],
                    "vitals": [],
                    "procedures": [],
                    "confidence_score": 0.0,
                    "extraction_summary": "Insufficient medical text for analysis",
                    "entities_found": 0
                }
                return {
                    "processing_mode": "real_ollama",
                    "model_used": self.model_name,
                    "extracted_data": extracted_data,
                    "raw_response": "Input too short for processing",
                    "success": True,
                    "api_time": 0.0,
                    "insufficient_input": True,
                    "reason": "Input text too short or empty"
                }

            # Prepare the medical analysis prompt
            prompt = f"""You are a medical AI assistant specializing in clinical text analysis and FHIR data extraction.

CRITICAL RULES:
- ONLY extract information that is explicitly present in the provided text
- DO NOT generate, invent, or create any medical information
- If no medical data is found, return empty arrays and "No data available"
- DO NOT use examples or placeholder data

TASK: Analyze the following medical text and extract structured medical information.

MEDICAL TEXT:
{medical_text}

Please extract and return a JSON response with the following structure:
{{
    "patient_info": "Patient name or identifier if found, otherwise 'No data available'",
    "conditions": ["list", "of", "medical", "conditions", "only", "if", "found"],
    "medications": ["list", "of", "medications", "only", "if", "found"],
    "vitals": ["list", "of", "vital", "signs", "only", "if", "found"],
    "procedures": ["list", "of", "procedures", "only", "if", "found"],
    "confidence_score": 0.85,
    "extraction_summary": "Brief summary of what was actually found (not generated)"
}}

Focus on medical accuracy and FHIR R4 compliance. Return only valid JSON. DO NOT GENERATE FAKE DATA."""

            try:
                # Make real HTTP request to Ollama API
                api_start_time = time.time()
                
                # Use the configured Ollama URL directly (already corrected in .env)
                ollama_url = self.ollama_base_url
                print(f"🔥 DEBUG: Using Ollama URL: {ollama_url}", file=sys.stderr)
                
                # Validate that we have the correct model loaded
                async with httpx.AsyncClient(trust_env=False, timeout=10) as test_client:
                    try:
                        # Check what models are available
                        models_response = await test_client.get(f"{ollama_url}/api/tags")
                        if models_response.status_code == 200:
                            models_data = models_response.json()
                            available_models = [model.get("name", "") for model in models_data.get("models", [])]
                            print(f"🔍 DEBUG: Available models: {available_models}", file=sys.stderr)
                            
                            if self.model_name not in available_models:
                                error_msg = f"❌ Model {self.model_name} not found. Available: {available_models}"
                                print(error_msg)
                                raise Exception(error_msg)
                        else:
                            print(f"⚠️ Could not check available models: {models_response.status_code}", file=sys.stderr)
                    except Exception as model_check_error:
                        print(f"⚠️ Model availability check failed: {model_check_error}", file=sys.stderr)
                        # Continue anyway, but log the issue
                
                async with httpx.AsyncClient(trust_env=False, timeout=self.timeout) as client:
                    response = await client.post(
                        f"{ollama_url}/api/generate",
                        json={
                            "model": self.model_name,
                            "prompt": prompt,
                            "stream": False,
                            "options": {
                                "temperature": self.temperature,
                                "top_p": self.top_p,
                                "num_predict": self.max_tokens
                            }
                        }
                    )
                    
                    api_time = time.time() - api_start_time
                    
                    # Log API call using centralized monitoring
                    monitor.log_ollama_api_call(
                        model=self.model_name,
                        url=ollama_url,
                        prompt_length=len(prompt),
                        success=response.status_code == 200,
                        response_time=api_time,
                        status_code=response.status_code,
                        error=None if response.status_code == 200 else response.text
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        generated_text = result.get("response", "")
                        
                        # Parse JSON from model response
                        parsing_start = time.time()
                        try:
                            # Extract JSON from the response (model might add extra text)
                            json_start = generated_text.find('{')
                            json_end = generated_text.rfind('}') + 1
                            if json_start >= 0 and json_end > json_start:
                                json_str = generated_text[json_start:json_end]
                                raw_extracted_data = json.loads(json_str)
                                
                                # Transform complex AI response to simple format for Pydantic compatibility
                                transformation_start = time.time()
                                extracted_data = self._transform_ai_response(raw_extracted_data)
                                transformation_time = time.time() - transformation_start
                                
                                # Log successful parsing using centralized monitoring
                                parsing_time = time.time() - parsing_start
                                entities_found = len(extracted_data.get("conditions", [])) + len(extracted_data.get("medications", []))
                                
                                monitor.log_ai_parsing(
                                    success=True,
                                    response_format="json",
                                    entities_extracted=entities_found,
                                    parsing_time=parsing_time
                                )
                                
                                # Log data transformation
                                monitor.log_data_transformation(
                                    input_format="complex_nested_json",
                                    output_format="pydantic_compatible",
                                    entities_transformed=entities_found,
                                    transformation_time=transformation_time,
                                    complex_nested=isinstance(raw_extracted_data.get("patient_info"), dict)
                                )
                                
                                # Log AI generation success
                                monitor.log_ai_generation(
                                    model=self.model_name,
                                    response_length=len(generated_text),
                                    processing_time=api_time,
                                    entities_found=entities_found,
                                    confidence=extracted_data.get("confidence_score", 0.0),
                                    processing_mode="real_ollama"
                                )
                                
                            else:
                                raise ValueError("No valid JSON found in response")
                                
                        except (json.JSONDecodeError, ValueError) as e:
                            # Log parsing failure using centralized monitoring
                            monitor.log_ai_parsing(
                                success=False,
                                response_format="malformed_json",
                                entities_extracted=0,
                                parsing_time=time.time() - parsing_start,
                                error=str(e)
                            )
                            print(f"⚠️ JSON parsing failed: {e}", file=sys.stderr)

                            # Fall back to rule-based extraction
                            return await self._process_with_rules(medical_text)
                        
                        # Update trace with success
                        if trace:
                            trace.update(output={
                                "status": "success",
                                "processing_mode": "real_ollama",
                                "entities_extracted": len(extracted_data.get("conditions", [])) + len(extracted_data.get("medications", [])),
                                "api_time": api_time,
                                "confidence": extracted_data.get("confidence_score", 0.0)
                            })
                        
                        return {
                            "processing_mode": "real_ollama",
                            "model_used": self.model_name,
                            "extracted_data": extracted_data,
                            "raw_response": generated_text[:500],  # First 500 chars for debugging
                            "success": True,
                            "api_time": api_time
                        }
                    else:
                        error_msg = f"Ollama API returned {response.status_code}: {response.text}"
                        raise Exception(error_msg)
                        
            except Exception as e:
                
                raise e
    
    async def _process_with_rules(self, medical_text):
        return {"success": True, "processing_mode": "rule_based_fallback",
                "model_used": "rules", "extracted_data": extract(medical_text)}

    def _transform_ai_response(self, raw_data: dict) -> dict:
        """Transform complex AI response to Pydantic-compatible format"""
        
        # Initialize with defaults
        transformed = {
            "patient_info": "Unknown Patient",
            "conditions": [],
            "medications": [],
            "vitals": [],
            "procedures": [],
            "confidence_score": 0.75
        }
        
        # Transform patient information
        patient_info = raw_data.get("patient_info", {})
        if isinstance(patient_info, dict):
            # Extract from nested structure
            name = patient_info.get("name", "")
            if not name and "given" in patient_info and "family" in patient_info:
                name = f"{' '.join(patient_info.get('given', []))} {patient_info.get('family', '')}"
            transformed["patient_info"] = name or "Unknown Patient"
        elif isinstance(patient_info, str):
            transformed["patient_info"] = patient_info
        
        # Transform conditions
        conditions = raw_data.get("conditions", [])
        transformed_conditions = []
        for condition in conditions:
            if isinstance(condition, dict):
                # Extract from complex structure
                name = condition.get("name") or condition.get("display") or condition.get("text", "")
                if name:
                    transformed_conditions.append(name)
            elif isinstance(condition, str):
                transformed_conditions.append(condition)
        transformed["conditions"] = transformed_conditions
        
        # Transform medications
        medications = raw_data.get("medications", [])
        transformed_medications = []
        for medication in medications:
            if isinstance(medication, dict):
                # Extract from complex structure
                name = medication.get("name") or medication.get("display") or medication.get("text", "")
                dosage = medication.get("dosage") or medication.get("dose", "")
                frequency = medication.get("frequency", "")
                
                # Combine medication info
                med_str = name
                if dosage:
                    med_str += f" {dosage}"
                if frequency:
                    med_str += f" {frequency}"
                
                if med_str.strip():
                    transformed_medications.append(med_str.strip())
            elif isinstance(medication, str):
                transformed_medications.append(medication)
        transformed["medications"] = transformed_medications
        
        # Transform vitals (if present)
        vitals = raw_data.get("vitals", [])
        transformed_vitals = []
        for vital in vitals:
            if isinstance(vital, dict):
                name = vital.get("name") or vital.get("type", "")
                value = vital.get("value", "")
                unit = vital.get("unit", "")
                
                vital_str = name
                if value:
                    vital_str += f": {value}"
                if unit:
                    vital_str += f" {unit}"
                    
                if vital_str.strip():
                    transformed_vitals.append(vital_str.strip())
            elif isinstance(vital, str):
                transformed_vitals.append(vital)
        transformed["vitals"] = transformed_vitals
        
        # Preserve confidence score
        confidence = raw_data.get("confidence_score", 0.75)
        if isinstance(confidence, (int, float)):
            transformed["confidence_score"] = min(max(confidence, 0.0), 1.0)
        
        # Generate summary
        total_entities = len(transformed["conditions"]) + len(transformed["medications"]) + len(transformed["vitals"])
        transformed["extraction_summary"] = f"AI extraction found {total_entities} entities: {len(transformed['conditions'])} conditions, {len(transformed['medications'])} medications, {len(transformed['vitals'])} vitals"
        
        return transformed



def assemble_result(text, kind, extract_entities, generate_fhir, source, model,
                    suggestions, fallback, started):
    """Only deterministic source-backed candidates may enter the draft."""
    facts = extract(text) if extract_entities else {}
    if extract_entities:
        facts["lab_report"] = kind == "lab_report" or "laboratory report" in text.lower()
        if suggestions:
            facts["unreviewed_model_suggestions"] = suggestions
    count = sum(len(facts.get(key, [])) for key in
                ("conditions", "medications", "observations", "blood_pressure"))
    bundle = build_bundle(facts) if generate_fhir and extract_entities else None
    validation = FhirValidator().validate_bundle(bundle) if bundle else None
    metadata = {"model_used": model, "fallback": fallback, "gpu_used": None, "vram_used": None,
                "processing_time": time.monotonic() - started, "source_metadata": source or {},
                "fhir_generated": bool(bundle), "review_state": "draft" if bundle else "none"}
    result = {"metadata": metadata, "extraction_results": {"entities_found": count},
              "extracted_data": json.dumps(facts, ensure_ascii=False), "fhir_validation": validation}
    if bundle:
        result["fhir_bundle"] = bundle
    return result
