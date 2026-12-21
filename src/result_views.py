"""Read-only Gradio summaries of the actual extraction and review outputs."""

from html import escape
from pathlib import Path


def _text(value):
    return escape(str(value)) if value is not None and value != "" else "Not provided"


def _card(title, badge, patient, content, footer):
    return (
        '<section class="ff-result" aria-live="polite">'
        f'<header><h3>{_text(title)}</h3><span>{_text(badge)}</span></header>'
        f'<div class="ff-patient"><span>Patient</span><strong>{_text(patient)}</strong></div>'
        f'{content}<footer>{_text(footer)}</footer></section>'
    )


def _message(status):
    # Errors and limit notices must stay visible even when there is no bundle.
    return f'<p class="ff-result-message" role="status">{escape(status.replace("**", ""))}</p>'


def _table(headings, rows):
    headers = "".join(f'<th scope="col">{escape(h)}</th>' for h in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{_text(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f'<table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table>'


def _measurement(row):
    return f"{row.get('comparator', '')}{row['value']} {row.get('unit') or '· Unit missing or unsupported'}"


def imaging_summary(status, analysis, bundle):
    if not bundle or not analysis.get("study_info"):
        return _message(status)
    resources = {entry["resource"]["resourceType"]: entry["resource"] for entry in bundle["entry"]}
    study = resources.get("ImagingStudy", {})
    patient = resources.get("Patient", {})
    identifiers = patient.get("identifier") or [{}]
    fields = [
        ("Patient ID", identifiers[0].get("value")),
        ("Study", study.get("description")),
        ("Study date", study.get("started")),
        ("Modality", (study.get("modality") or [{}])[0].get("code")),
        ("Source file", analysis["file_info"]["filename"]),
    ]
    details = "".join(f"<dt>{k}</dt><dd>{_text(v)}</dd>" for k, v in fields)
    return _card(
        "Imaging study", "Metadata only", analysis["patient_info"]["name"],
        f'<dl>{details}</dl>',
        f"FHIR R4 · {' and '.join(resources)}. No image interpretation.",
    )


def draft_summary(status, facts, bundle, requested, filename=None):
    if not facts or "error" in facts:
        return _message(status)
    groups = []
    for label, key in (("Conditions mentioned", "conditions"), ("Medications mentioned", "medications")):
        if facts.get(key):
            items = "".join(f"<li>{_text(term)}</li>" for term in facts[key])
            groups.append(f"<h4>{label}</h4><ul>{items}</ul>")
    qualifiers = {
        "family": "Family history", "negated": "Negated or stopped",
        "historical": "Historical", "uncertain": "Uncertain",
    }
    other = [
        (m["text"], qualifiers.get(m["context"], m["context"]), m["line"])
        for m in facts.get("mentions", []) if m["context"] != "present"
    ]
    if other:
        groups.append(_table(("Other mentions", "Context", "Line"), other))
    measurements = [
        ("Blood pressure", f"{bp['systolic']}/{bp['diastolic']} {bp['unit'] or '· Unit missing'}")
        for bp in facts.get("blood_pressure", [])
    ]
    for row in facts.get("observations", []):
        annotation = " · Possible duplicate" if "duplicate_of" in row else ""
        measurements.append((row["test"] + annotation, _measurement(row)))
    if measurements:
        groups.insert(0, _table(("Measurement", "Result in source"), measurements))
    if not groups:
        groups.append("<p>No supported measurements or mentions found. Check the original.</p>")
    skipped = facts.get("unrecognized") or []
    if skipped:
        # A medication or date can be recognized elsewhere in the same note.
        lines = _table(("Line", "Source"), [(r["line"], r["source"]) for r in skipped])
        groups.append(
            "<details><summary>Lines to check for missed lab results "
            f"({len(skipped)})</summary><p>These lines may contain other information, "
            f"such as doses or dates.</p>{lines}</details>"
        )
    if (facts.get("draft_validation") or {}).get("is_valid") is False:
        detail = "R4 checks failed. See extracted data."
    elif bundle:
        count = len(bundle["entry"])
        detail = f"FHIR R4 draft · {count} resource{'s' if count != 1 else ''}."
    elif requested:
        detail = "No R4 draft generated."
    else:
        detail = "R4 draft not requested."
    source = f'<p class="ff-origin">{_text(Path(filename).name)}</p>' if filename else ""
    return _card(
        "Document summary" if filename else "Note summary", "Unreviewed", facts.get("patient"),
        source + "".join(groups), f"{detail} Verify all mentions against the source.",
    )


def reviewed_summary(patient, result):
    rows = []
    for entry in result["review"]:
        original, decision = entry["original"], entry["decision"]
        approved = decision["action"] == "approve"
        # A held value is shown as recorded in the source, never as an exported measurement.
        rows.append((original["test"], _measurement(decision if approved else original),
                     "Approved" if approved else "Held · excluded"))
    return _card(
        "Review summary", "Synthetic report", patient,
        _table(("Test", "Value", "Decision"), rows),
        "Both downloads include approved results only. The CSV omits the patient name.",
    )
