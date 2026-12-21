"""Source-linked candidates and deterministic R4 mapping for synthetic reports."""

import re
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from .fhir_validator import FhirValidator
from .lab_rows import UNITS, numeric_value, parse_line, patient_name

CONDITIONS = re.compile(
    r"\b(?:hypertension|(?:type [12] )?diabetes(?: mellitus)?|pneumonia|asthma|copd|"
    r"depression|anxiety|arthritis|cancer|stroke|heart disease|kidney disease|liver disease|"
    r"chest pain|acute coronary syndrome|myocardial infarction|angina|atrial fibrillation)\b",
    re.IGNORECASE,
)
MEDICATION = re.compile(
    r"\b(?:aspirin|lisinopril|atorvastatin|metformin|metoprolol|warfarin|insulin|amoxicillin)"
    r"(?:\s+\d+(?:\.\d+)?\s*(?:mg|g|ml|units?))?(?:\s+(?:once daily|twice daily|daily|bid|tid|nightly))?\b",
    re.IGNORECASE,
)
BP = re.compile(r"\b(?:BP|blood pressure)\s*:?\s*(\d{2,3})/(\d{2,3})\s*(mmHg)?\b", re.IGNORECASE)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    line: int
    source: str
    action: Literal["approve", "hold"]
    value: str = ""
    unit: str = ""
    comparator: Literal["", "<", ">", "<=", ">="] = ""


def _context(line, match, section):
    # Limit scope at contrast and sentence boundaries. Preserve the underlying evidence.
    before = re.split(r"[.;!?]|\b(?:but|however)\b", line[: match.start()], flags=re.IGNORECASE)[-1]
    after = re.split(r"[.;!?,]|\b(?:but|however|and)\b", line[match.end() :], flags=re.IGNORECASE)[0]
    prefix = section + " " + before
    if re.search(
        r"\b(family history|fhx|mother|father|sister|brother|parent|grandmother|grandfather)\b",
        prefix,
        re.IGNORECASE,
    ):
        return "family"
    if re.search(
        r"\b(no|denies|denied|negative for|without|never|not|absence of|stopped|discontinued)\b",
        prefix,
        re.IGNORECASE,
    ):
        return "negated"
    if re.search(
        r"\b(ruled out|absent|negative|resolved|discontinued|stopped|denied)\b", after, re.IGNORECASE
    ):
        return "negated"
    if (
        re.search(
            r"\b(rule out|r/o|possible|possible diagnosis|suspect\w*|evaluate for|query|risk of|might|may|consider|cannot exclude|allerg\w*)\b",
            prefix,
            re.IGNORECASE,
        )
        or "?" in line
    ):
        return "uncertain"
    if re.search(r"\b(history of|past medical history|pmh|previous|prior|hx)\b", prefix, re.IGNORECASE):
        return "historical"
    return "present"


def extract(text):
    """Match the supported vocabulary. Unrecognized rows remain visible in the source."""
    facts = {
        "patient": patient_name(text),
        "unrecognized": [],
        "conditions": [],
        "medications": [],
        "observations": [],
        "mentions": [],
        "blood_pressure": [],
    }
    seen = {}
    offset, section, page = 0, "", 1
    for line_no, raw in enumerate(text.split("\n"), 1):
        line = raw.rstrip("\r")
        start = offset
        offset += len(raw) + 1
        if line.startswith("[PAGE ") and line.endswith("]") and line[6:-1].isdigit():
            page = int(line[6:-1])
            continue
        if re.fullmatch(r"\s*[\w /-]+:\s*", line):
            section = line
            continue
        rows, skipped = parse_line(line, line_no, page, start)
        facts["unrecognized"].extend(skipped)
        for row in rows:
            key = row["source"].strip()
            if key in seen:
                row["duplicate_of"] = seen[key]
            else:
                seen[key] = row["line"]
            facts["observations"].append(row)
        if rows:
            continue
        if re.match(r"^\s*(?:patient(?: name)?|name|pt):", line, re.IGNORECASE) and not re.search(
            r"[,;]", line
        ):
            continue
        for kind, pattern in (
            ("conditions", CONDITIONS),
            ("medications", MEDICATION),
            ("blood_pressure", BP),
        ):
            for match in pattern.finditer(line):
                context = _context(line, match, section)
                facts["mentions"].append(
                    {
                        "kind": kind,
                        "text": match[0],
                        "context": context,
                        "line": line_no,
                        "start": start + match.start(),
                        "end": start + match.end(),
                        "source": line,
                    }
                )
                if context != "present":
                    continue
                if kind == "blood_pressure":
                    facts[kind].append(
                        {"systolic": int(match[1]), "diastolic": int(match[2]), "unit": match[3] or ""}
                    )
                elif match[0].lower() not in {v.lower() for v in facts[kind]}:
                    facts[kind].append(match[0])
    observations = facts["observations"]
    facts["coverage"] = {
        "recognized": len(observations),
        "unrecognized": len(facts["unrecognized"]),
        "missing_units": sum(not r["unit"] for r in observations),
        "duplicates": sum("duplicate_of" in r for r in observations),
    }
    return facts


def _quantity(row):
    number = numeric_value(row["value"])
    quantity = {"value": number, "unit": row["unit"]}
    if row["comparator"]:
        quantity["comparator"] = row["comparator"]
    return quantity


def validate_measurement(row):
    if row["unit"] not in UNITS:
        raise ValueError(f"Check the unit at line {row['line']} or hold the result.")
    _quantity(row)


def build_bundle(facts):
    """R4 collection. Technical UUIDs never serve as patient identifiers."""
    entries = []

    def add(resource):
        key = str(uuid4())
        resource["id"] = key
        url = "urn:uuid:" + key
        entries.append({"fullUrl": url, "resource": resource})
        return {"reference": url}

    subject = {}
    name = facts.get("patient") or facts.get("patient_name")
    if name and name.lower() not in {"unknown patient", "undefined", "patient from document"}:
        subject["subject"] = add({"resourceType": "Patient", "name": [{"text": name}]})
    if subject:
        for term in facts.get("conditions", []):
            add({"resourceType": "Condition", "code": {"text": term}, **subject})
        for med in facts.get("medications", []):
            add(
                {
                    "resourceType": "MedicationStatement",
                    "status": "unknown",
                    "medicationCodeableConcept": {"text": med},
                    **subject,
                }
            )
    results = []
    for row in facts.get("observations", []):
        if not row["unit"] or "duplicate_of" in row:
            continue
        code = {"text": row["test"]}
        if row.get("loinc"):
            code["coding"] = [{"system": "http://loinc.org", "code": row["loinc"]}]
        annotations = {}
        if row.get("reference_range"):
            annotations["referenceRange"] = [{"text": row["reference_range"]}]
        if row.get("flag"):
            annotations["interpretation"] = [{"text": row["flag"]}]
        results.append(
            add(
                {
                    "resourceType": "Observation",
                    "status": "unknown",
                    "code": code,
                    "valueQuantity": _quantity(row),
                    **annotations,
                    **subject,
                }
            )
        )
    if results and facts.get("lab_report"):
        add(
            {
                "resourceType": "DiagnosticReport",
                "status": "unknown",
                "code": {"text": "Laboratory report"},
                "result": results,
                **subject,
            }
        )
    for bp in facts.get("blood_pressure", []):
        if bp["unit"]:
            add(
                {
                    "resourceType": "Observation",
                    "status": "unknown",
                    **subject,
                    "code": {"text": "Blood pressure"},
                    "component": [
                        {
                            "code": {"text": k.title()},
                            "valueQuantity": {"value": bp[k], "unit": bp["unit"]},
                        }
                        for k in ("systolic", "diastolic")
                    ],
                }
            )
    if not entries:
        return None
    return {"resourceType": "Bundle", "type": "collection", "entry": entries}


def review_lab(text, decisions, patient):
    """Re-extract from the supplied source and accept an explicit decision for every lab row."""
    facts = extract(text)
    rows = facts["observations"]
    if (
        not patient
        or not patient.strip()
        or patient.strip().lower() in {"unknown patient", "undefined", "patient from document"}
    ):
        raise ValueError("Confirm the synthetic patient name before export.")
    if not rows or len(decisions) != len(rows):
        raise ValueError("Decide every extracted row before export.")
    approved, history = [], []
    for row, item in zip(rows, decisions):
        decision = Decision.model_validate(item)
        if (decision.line, decision.source) != (row["line"], row["source"]):
            raise ValueError("Source changed. Extract again before review.")
        if decision.action == "approve":
            edited = {**row, **decision.model_dump(include={"value", "unit", "comparator"})}
            validate_measurement(edited)
            # Approval explicitly includes a suspected duplicate. Never re-interpret edited values.
            edited.pop("duplicate_of", None)
            if edited["unit"] != row["unit"]:
                edited.pop("reference_range", None)
            if any(edited[k] != row[k] for k in ("value", "comparator", "unit")):
                edited.pop("flag", None)
            approved.append(edited)
        history.append({"original": row, "decision": decision.model_dump()})
    if not approved:
        raise ValueError("At least one complete row must be approved.")
    bundle = build_bundle({"patient": patient.strip(), "observations": approved, "lab_report": True})
    validation = FhirValidator().validate_bundle(bundle)
    return {
        "success": validation["is_valid"],
        "review": history,
        "coverage": facts["coverage"],
        "unrecognized": facts["unrecognized"],
        "validation": validation,
        "fhir_bundle": bundle if validation["is_valid"] else None,
    }
