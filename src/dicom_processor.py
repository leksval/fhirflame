"""
Simple DICOM Processor for FhirFlame
Basic DICOM file processing with FHIR conversion
"""

import os
import time
from .fhir_validator import FhirValidator
import uuid
from typing import Dict, Any
from .monitoring import monitor

try:
    import pydicom

    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False


class DICOMProcessor:
    """DICOM processor with fallback processing when pydicom unavailable"""

    def __init__(self):
        self.pydicom_available = PYDICOM_AVAILABLE
        if not PYDICOM_AVAILABLE:
            print("⚠️ pydicom not available - using fallback DICOM processing")

    @monitor.track_operation("dicom_processing")
    async def process_dicom_file(self, file_path: str) -> Dict[str, Any]:
        """Process DICOM file and convert to basic FHIR bundle"""

        if self.pydicom_available:
            return await self._process_with_pydicom(file_path)
        else:
            return await self._process_with_fallback(file_path)

    async def _process_with_pydicom(self, file_path: str) -> Dict[str, Any]:
        """Process DICOM file using pydicom library"""
        try:
            started = time.monotonic()
            dicom_data = pydicom.dcmread(file_path, stop_before_pixels=True)
            # Extract basic information
            patient_info = self._extract_patient_info(dicom_data)
            study_info = self._extract_study_info(dicom_data)

            # Create basic FHIR bundle
            fhir_bundle = self._create_fhir_bundle(patient_info, study_info)

            validation = FhirValidator().validate_bundle(fhir_bundle)
            if not validation["is_valid"]:
                raise ValueError("Invalid DICOM metadata for R4 output")
            return {
                "status": "success",
                "file_path": file_path,
                "file_size": os.path.getsize(file_path),
                "patient_name": patient_info.get("name", "Unknown"),
                "study_description": study_info.get("description", "Unknown"),
                "modality": study_info.get("modality", "Unknown"),
                "fhir_bundle": fhir_bundle,
                "processing_time": time.monotonic() - started,
                "fhir_validation": validation,
                "extracted_text": f"DICOM file processed: {os.path.basename(file_path)}",
            }

        except Exception as e:
            monitor.log_event("dicom_processing_error", {"error": str(e), "file": file_path})
            return {"status": "error", "file_path": file_path, "error": str(e), "processing_time": 0.0}

    async def _process_with_fallback(self, file_path: str) -> Dict[str, Any]:
        """Fallback DICOM processing when pydicom is not available"""
        try:
            # Basic file information
            filename = os.path.basename(file_path)

            # CRITICAL: No dummy patient data in production - fail properly when DICOM processing fails
            raise Exception(
                f"DICOM processing failed for {filename}. Cannot extract real patient data. Will not generate fake medical information for safety and compliance."
            )

        except Exception as e:
            monitor.log_event("dicom_fallback_error", {"error": str(e), "file": file_path})
            return {
                "status": "error",
                "file_path": file_path,
                "error": f"Fallback processing failed: {str(e)}",
                "processing_time": 0.0,
                "fallback_used": True,
            }

    def _extract_patient_info(self, dicom_data) -> Dict[str, str]:
        """Extract patient information from DICOM"""
        try:
            patient_name = str(dicom_data.get("PatientName", "Unknown Patient"))
            patient_id = str(dicom_data.get("PatientID", "Unknown ID"))
            patient_birth_date = str(dicom_data.get("PatientBirthDate", ""))
            patient_sex = str(dicom_data.get("PatientSex", ""))

            return {
                "name": patient_name,
                "id": patient_id,
                "birth_date": patient_birth_date,
                "sex": patient_sex,
            }
        except Exception:
            return {"name": "Unknown Patient", "id": "Unknown ID", "birth_date": "", "sex": ""}

    def _extract_study_info(self, dicom_data) -> Dict[str, str]:
        """Extract study information from DICOM"""
        try:
            study_description = str(dicom_data.get("StudyDescription", "Unknown Study"))
            study_date = str(dicom_data.get("StudyDate", ""))
            modality = str(dicom_data.get("Modality", "Unknown"))
            study_id = str(dicom_data.get("StudyID", "Unknown"))

            return {
                "description": study_description,
                "date": study_date,
                "modality": modality,
                "id": study_id,
            }
        except Exception:
            return {"description": "Unknown Study", "date": "", "modality": "Unknown", "id": "Unknown"}

    def _create_fhir_bundle(
        self, patient_info: Dict[str, str], study_info: Dict[str, str]
    ) -> Dict[str, Any]:
        """Create basic FHIR bundle from DICOM data"""

        identifier = patient_info["id"]
        name = patient_info["name"]
        if identifier in ("", "Unknown ID") and name in ("", "Unknown Patient"):
            raise ValueError("DICOM lacks a patient reference")
        patient = {"resourceType": "Patient", "id": str(uuid.uuid4())}
        if name not in ("", "Unknown Patient"):
            patient["name"] = [{"text": name}]
        if identifier not in ("", "Unknown ID"):
            patient["identifier"] = [{"value": identifier}]
        if patient_info["birth_date"]:
            patient["birthDate"] = self._format_dicom_date(patient_info["birth_date"])
        if patient_info["sex"]:
            patient["gender"] = {"M": "male", "F": "female", "O": "other"}.get(
                patient_info["sex"], "unknown"
            )
        study = {
            "resourceType": "ImagingStudy",
            "id": str(uuid.uuid4()),
            "status": "unknown",
            "subject": {"reference": "urn:uuid:" + patient["id"]},
        }
        if study_info["description"] not in ("", "Unknown Study"):
            study["description"] = study_info["description"]
        if study_info["date"]:
            study["started"] = self._format_dicom_date(study_info["date"])
        if study_info["modality"] not in ("", "Unknown"):
            study["modality"] = [
                {
                    "system": "http://dicom.nema.org/resources/ontology/DCM",
                    "code": study_info["modality"],
                }
            ]
        return {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [{"fullUrl": "urn:uuid:" + r["id"], "resource": r} for r in (patient, study)],
        }

    def _format_dicom_date(self, dicom_date: str) -> str:
        """Format DICOM date (YYYYMMDD) to ISO format"""
        try:
            if len(dicom_date) == 8:
                year = dicom_date[:4]
                month = dicom_date[4:6]
                day = dicom_date[6:8]
                return f"{year}-{month}-{day}"
            return dicom_date
        except Exception:
            return dicom_date


# Global instance - always create, fallback handling is internal
dicom_processor = DICOMProcessor()
