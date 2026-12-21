// Saved output of the built-in synthetic Gradio example. See tests/test_site_example.py.
const labExample = {
  "text": "LABORATORY REPORT\nPatient: Alex Example\nCollection Date: 2026-01-03\n\nSodium: 139 mmol/L\nPotassium: 4.2\nChloride: 102 mmol/L\nGlucose: 97 mg/dL",
  "success": true,
  "review": [
    {
      "original": {
        "line": 5,
        "page": 1,
        "source": "Sodium: 139 mmol/L",
        "start": 69,
        "end": 87,
        "test": "Sodium",
        "loinc": "",
        "value": "139",
        "unit": "mmol/L",
        "comparator": "",
        "flag": "",
        "reference_range": ""
      },
      "decision": {
        "line": 5,
        "source": "Sodium: 139 mmol/L",
        "action": "approve",
        "value": "139",
        "unit": "mmol/L",
        "comparator": ""
      }
    },
    {
      "original": {
        "line": 6,
        "page": 1,
        "source": "Potassium: 4.2",
        "start": 88,
        "end": 102,
        "test": "Potassium",
        "loinc": "",
        "value": "4.2",
        "unit": "",
        "comparator": "",
        "flag": "",
        "reference_range": ""
      },
      "decision": {
        "line": 6,
        "source": "Potassium: 4.2",
        "action": "hold",
        "value": "4.2",
        "unit": "",
        "comparator": ""
      }
    },
    {
      "original": {
        "line": 7,
        "page": 1,
        "source": "Chloride: 102 mmol/L",
        "start": 103,
        "end": 123,
        "test": "Chloride",
        "loinc": "",
        "value": "102",
        "unit": "mmol/L",
        "comparator": "",
        "flag": "",
        "reference_range": ""
      },
      "decision": {
        "line": 7,
        "source": "Chloride: 102 mmol/L",
        "action": "approve",
        "value": "102",
        "unit": "mmol/L",
        "comparator": ""
      }
    },
    {
      "original": {
        "line": 8,
        "page": 1,
        "source": "Glucose: 97 mg/dL",
        "start": 124,
        "end": 141,
        "test": "Glucose",
        "loinc": "",
        "value": "97",
        "unit": "mg/dL",
        "comparator": "",
        "flag": "",
        "reference_range": ""
      },
      "decision": {
        "line": 8,
        "source": "Glucose: 97 mg/dL",
        "action": "approve",
        "value": "97",
        "unit": "mg/dL",
        "comparator": ""
      }
    }
  ],
  "coverage": {
    "recognized": 4,
    "unrecognized": 0,
    "missing_units": 1,
    "duplicates": 0
  },
  "unrecognized": [],
  "validation": {
    "is_valid": true,
    "fhir_version": "R4",
    "validation_level": "standard",
    "engine": "google-fhir-r4",
    "scope": "R4 structure and selected bundle invariants",
    "profiles_checked": false,
    "bundle_profile": null,
    "terminology_checked": false,
    "errors": [],
    "operation_outcome": {
      "resourceType": "OperationOutcome",
      "issue": [
        {
          "severity": "information",
          "code": "informational",
          "diagnostics": "R4 structural checks passed. Profiles and terminology unchecked."
        }
      ]
    }
  },
  "fhir_bundle": {
    "resourceType": "Bundle",
    "type": "collection",
    "entry": [
      {
        "fullUrl": "urn:uuid:def72ef0-d060-4e6c-aaf4-7a6128c3826b",
        "resource": {
          "resourceType": "Patient",
          "name": [
            {
              "text": "Alex Example"
            }
          ],
          "id": "def72ef0-d060-4e6c-aaf4-7a6128c3826b"
        }
      },
      {
        "fullUrl": "urn:uuid:7eb63907-e38e-42ce-ab15-5383d193e2d4",
        "resource": {
          "resourceType": "Observation",
          "status": "unknown",
          "code": {
            "text": "Sodium"
          },
          "valueQuantity": {
            "value": 139,
            "unit": "mmol/L"
          },
          "subject": {
            "reference": "urn:uuid:def72ef0-d060-4e6c-aaf4-7a6128c3826b"
          },
          "id": "7eb63907-e38e-42ce-ab15-5383d193e2d4"
        }
      },
      {
        "fullUrl": "urn:uuid:15dc4db5-8fc2-4394-9f41-176378b8e498",
        "resource": {
          "resourceType": "Observation",
          "status": "unknown",
          "code": {
            "text": "Chloride"
          },
          "valueQuantity": {
            "value": 102,
            "unit": "mmol/L"
          },
          "subject": {
            "reference": "urn:uuid:def72ef0-d060-4e6c-aaf4-7a6128c3826b"
          },
          "id": "15dc4db5-8fc2-4394-9f41-176378b8e498"
        }
      },
      {
        "fullUrl": "urn:uuid:b8cbc60a-f4f6-42c9-9c7b-dc1f71b6c624",
        "resource": {
          "resourceType": "Observation",
          "status": "unknown",
          "code": {
            "text": "Glucose"
          },
          "valueQuantity": {
            "value": 97,
            "unit": "mg/dL"
          },
          "subject": {
            "reference": "urn:uuid:def72ef0-d060-4e6c-aaf4-7a6128c3826b"
          },
          "id": "b8cbc60a-f4f6-42c9-9c7b-dc1f71b6c624"
        }
      },
      {
        "fullUrl": "urn:uuid:f75a1bab-5f13-4938-ac5b-176d227e2be6",
        "resource": {
          "resourceType": "DiagnosticReport",
          "status": "unknown",
          "code": {
            "text": "Laboratory report"
          },
          "result": [
            {
              "reference": "urn:uuid:7eb63907-e38e-42ce-ab15-5383d193e2d4"
            },
            {
              "reference": "urn:uuid:15dc4db5-8fc2-4394-9f41-176378b8e498"
            },
            {
              "reference": "urn:uuid:b8cbc60a-f4f6-42c9-9c7b-dc1f71b6c624"
            }
          ],
          "subject": {
            "reference": "urn:uuid:def72ef0-d060-4e6c-aaf4-7a6128c3826b"
          },
          "id": "f75a1bab-5f13-4938-ac5b-176d227e2be6"
        }
      }
    ]
  },
  "csv": "﻿page,line,test,loinc,comparator,value,unit,reference_range,flag\r\n1,5,Sodium,,,139,mmol/L,,\r\n1,7,Chloride,,,102,mmol/L,,\r\n1,8,Glucose,,,97,mg/dL,,\r\n"
};
