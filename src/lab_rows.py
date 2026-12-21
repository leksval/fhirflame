"""Conservative parsing of typed, single-patient laboratory reports."""

import re
from decimal import Decimal

ANALYTES = (
    "white blood cell count",
    "red blood cell count",
    "hemoglobin",
    "hematocrit",
    "platelet count",
    "glucose",
    "bun",
    "creatinine",
    "egfr",
    "sodium",
    "potassium",
    "chloride",
    "total cholesterol",
    "ldl cholesterol",
    "hdl cholesterol",
    "triglycerides",
    "hba1c",
    "calcium",
    "albumin",
    "bilirubin",
    "alt",
    "ast",
    "wbc",
    "rbc",
    "tsh",
    "heart rate",
    "temperature",
    "respiratory rate",
)

ALIASES = {"na": "Sodium", "k": "Potassium", "cl": "Chloride", "crp": "C-reactive protein"}
NAMES = "|".join((*ANALYTES, *ALIASES, "c-reactive protein"))
# Explicit spellings preserve case and scale. Do not assign units based on the test.
UNITS = frozenset(
    [
        "%",
        "mg/dL",
        "g/dL",
        "g/L",
        "mg/L",
        "mg/mL",
        "ng/mL",
        "ng/dL",
        "ng/L",
        "pg/mL",
        "pg/dL",
        "mcg/dL",
        "mcg/L",
        "mmol/L",
        "mol/L",
        "mEq/L",
        "mOsm/kg",
        "U/L",
        "IU/L",
        "IU/mL",
        "mIU/L",
        "mIU/mL",
        "uIU/mL",
        "K/uL",
        "M/uL",
        "10^3/uL",
        "10^6/uL",
        "10^9/L",
        "10^12/L",
        "x10^9/L",
        "x10^12/L",
        "umol/L",
        "ug/L",
        "ug/dL",
        "fL",
        "pg",
        "mL/min",
        "mL/min/1.73m2",
        "mL/min/1.73m²",
        "bpm",
        "beats/min",
        "breaths/min",
        "/min",
        "°C",
        "°F",
        "C",
        "F",
        "mmHg",
    ]
)
UNITS |= {u.replace("u", symbol) for u in UNITS if "u" in u for symbol in ("µ", "μ")}
NUMBER = r"[+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+)(?:[eE][+-]?[0-9]{1,2})?"
HEAD = rf"({NAMES})\b\s*(?:\[(?:LOINC\s*)?(\d{{1,7}}-\d)\])?"
LABEL = rf"{HEAD}\s*[:=]?\s*"
LAB = re.compile(
    rf"^\s*[-•]?\s*{LABEL}([<>]=?|≤|≥)?\s*({NUMBER})(?![\d.,/+-]|[eE][+-]?\d)", re.IGNORECASE
)
# Split before a new result, keeping the decimal comma and range text in their own segment.
BOUNDARY = re.compile(
    rf"(?<!\s)(?:\s*[,;|]\s*|\s+)(?={HEAD}\s*(?:[:=<>≤≥+-]|\d|[.,]\d))"
    r"|(?<!\s)(?:\s*[,;|]\s*|\s{2,})"
    r"(?!(?:normal|target|optimal|range|ref(?:erence)?|H|L|high|low|elevated)\b)"
    r"(?=[A-Za-z][\w-]*(?: [\w-]+){0,4}\s*[:=]\s*[<>≤≥+-]?\d)",
    re.IGNORECASE,
)
UNKNOWN = re.compile(
    rf"^\s*[-•]?\s*(?:{NAMES})\b\s*[:=]"
    r"|^\s*[-•]?\s*[A-Za-z][\w /().-]{0,50}?(?:\s*[:=]\s*|\s+)(?:[<>≤≥]=?\s*)?[+-]?[.,]?\d",
    re.IGNORECASE,
)
METADATA = re.compile(
    r"^\s*(?:patient|name|dob|date|mrn|age|sex|gender|page|time|collection|collected|reported|"
    r"accession|specimen|sample|report|lab id|notes?|normal|reference|range|target|optimal|bp|blood pressure)\b",
    re.IGNORECASE,
)
IDENTITY = re.compile(
    r"(?:^|[,;|\s])(patient(?: name| id)?|pt|name|mrn|medical record number)\s*[:=]\s*"
    r"([^;|\t]+?)(?=,?\s+(?:patient(?: name| id)?|pt|name|mrn|medical record number|age|dob|sex|gender)\s*[:=]"
    r"|,\s*(?:\d|[\w-]+[:=])|[;|\t]|$)",
    re.IGNORECASE,
)
FLAG = re.compile(
    r"^(critical high|critical low|high|low|elevated|abnormal|normal|HH|LL|H|L)\b(?!\s*(?:[:=]|range\b))",
    re.IGNORECASE,
)
TRAILING_FLAG = re.compile(
    r"[\s(\[]+(critical high|critical low|high|low|elevated|abnormal|normal|HH|LL|H|L)$", re.IGNORECASE
)
REFERENCE = re.compile(
    r"^(?:(?:reference(?: range| interval)?|ref(?:\.? range)?|normal(?: range)?|range|optimal|target)\s*[:=]?\s*"
    r"(?=[<>≤≥+.,\d-])[^()\[\];|]+|[+-]?[\d.,]+\s*[-–]\s*[+-]?[\d.,]+)$",
    re.IGNORECASE,
)


def patient_name(text):
    identities = {}
    for line in text.splitlines():
        for match in IDENTITY.finditer(line):
            label, name = match.groups()
            field = label.lower()
            if field == "pt" and re.match(
                r"[<>]?\d+(?:[.,]\d+)?\s*(?:s|sec|seconds?)\b", name, re.IGNORECASE
            ):
                # PT can also denote a numeric test result.
                continue
            if field == "name" and line[: match.start()].strip():
                continue
            if field == "medical record number":
                field = "mrn"
            elif field not in ("mrn", "patient id"):
                field = "name"
            value = " ".join(name.split())
            if value and identities.setdefault(field, value).casefold() != value.casefold():
                raise ValueError(
                    "Conflicting patient headers. Split the report by patient and extract again."
                )
    return identities.get("name")


def numeric_value(raw):
    if len(raw) > 24 or not re.fullmatch(NUMBER, raw) or re.fullmatch(r"[+-]?[1-9]\d{0,2},\d{3}", raw):
        raise ValueError("Check the numeric value. Use a decimal point and omit thousands separators.")
    value = Decimal(raw.replace(",", "."))
    if abs(value.adjusted()) > 18:
        raise ValueError("Numeric value outside supported precision.")
    number = int(value) if value == value.to_integral() else float(value)
    if Decimal(str(number)) != value:
        raise ValueError("Value cannot be represented without rounding.")
    return number


def annotations(tail):
    text = tail.strip(" \t()[]")
    flag = FLAG.match(text)
    if flag:
        text = text[flag.end() :].strip(" \t-–()[]")
    elif trailing := TRAILING_FLAG.search(text):
        reference = REFERENCE.fullmatch(text[: trailing.start()].rstrip(" )]"))
        if reference:
            return trailing[1], reference[0]
    reference = REFERENCE.fullmatch(text)
    return flag[0] if flag else "", reference[0] if reference else ""


def suggest_unit(rows, decisions, index):
    """Return a possible unit and its source rows. Never change extracted measurements."""
    target = rows[index]
    if target["unit"]:
        return None
    match = LAB.match(target["source"])
    # A token the parser did not understand might be an explicit, unsupported unit.
    if not match:
        return None
    tail = target["source"][match.end() :].strip()
    if tail and not (target["flag"] or target["reference_range"]):
        return None

    test = target["test"].casefold()
    panel = {"sodium", "potassium", "chloride"}
    repeated, neighbors = [], []
    for i, row in enumerate(rows):
        if not row["unit"] or "duplicate_of" in row:
            continue
        name = row["test"].casefold()
        if name == test:
            if target["loinc"] and row["loinc"] and row["loinc"] != target["loinc"]:
                return None
            repeated.append(i)
        elif (
            test in panel
            and name in panel
            and row["page"] == target["page"]
            and abs(row["line"] - target["line"]) <= 2
        ):
            neighbors.append(i)

    # Narrow fallback for the two panel layouts in the app's synthetic examples.
    if not repeated and {rows[i]["test"].casefold() for i in neighbors} != panel - {test}:
        return None
    evidence = repeated or neighbors
    unit = rows[evidence[0]]["unit"]
    if not repeated and unit not in {"mmol/L", "mEq/L"}:
        return None

    references = {}
    for i in evidence:
        row, decision = rows[i], decisions[i]
        if row["unit"] != unit or (
            decision and (decision["action"] == "hold" or decision["unit"] != unit)
        ):
            return None
        references.setdefault(row["test"].casefold(), row)
    return unit, list(references.values())


def parse_line(line, line_no, page, offset):
    rows, skipped = [], []
    left = 0
    for boundary in [*BOUNDARY.finditer(line), None]:
        right = boundary.start() if boundary else len(line)
        source = line[left:right]
        match = LAB.match(source)
        looks_like_result = not METADATA.match(source) and UNKNOWN.search(source)
        if boundary and not match and not looks_like_result:
            # Do not turn a narrative such as "Target glucose: 97" into a measurement.
            continue
        location = {
            "line": line_no,
            "page": page,
            "source": source,
            "start": offset + left,
            "end": offset + right,
        }
        left = boundary.end() if boundary else len(line)
        if not match:
            if looks_like_result:
                skipped.append({**location, "reason": "Unsupported test or result format"})
            continue
        test, loinc, comparator, value = match.groups("")
        try:
            numeric_value(value)
        except ValueError as exc:
            skipped.append({**location, "reason": str(exc)})
            continue
        tail = source[match.end() :].strip()
        token = re.split(r"[\s(\[]", tail, maxsplit=1)[0]
        unit = token if token in UNITS else ""
        flag, reference = annotations(tail[len(unit) :])
        rows.append(
            {
                **location,
                "test": ALIASES.get(test.lower(), test),
                "loinc": loinc,
                "value": value.replace(",", "."),
                "unit": unit,
                "comparator": comparator.replace("≤", "<=").replace("≥", ">="),
                "flag": flag,
                "reference_range": reference,
            }
        )
    return rows, skipped
