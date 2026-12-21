"""Session-scoped Gradio review of typed synthetic reports."""

import asyncio
import base64
import csv
import html
import io
import json
from pathlib import Path

import gradio as gr

from rate_limiter import enforce_rate_limit, get_user_id_from_request

from .file_processor import local_processor
from .lab_rows import UNITS, suggest_unit
from .review import review_lab
from .result_views import reviewed_summary
from .workflow_orchestrator import process_text

REVIEW_SHORTCUTS = """() => {
    if (window.fhirFlameReviewKeys) return;
    window.fhirFlameReviewKeys = true;
    document.addEventListener("keydown", event => {
        if (event.defaultPrevented || event.isComposing || event.repeat || event.altKey ||
            !(event.ctrlKey || event.metaKey) || event.key !== "Enter") return;
        const id = event.shiftKey ? "lab-hold" : "lab-approve";
        const button = document.getElementById(id);
        if (!button || !button.getClientRects().length || button.disabled) return;
        event.preventDefault();
        button.click();
    });
}"""

SAMPLE = """LABORATORY REPORT
Patient: Alex Example
Collection Date: 2026-01-03

Sodium: 139 mmol/L
Potassium: 4.2
Chloride: 102 mmol/L
Glucose: 97 mg/dL"""


async def start_review(text):
    result = await process_text(text, "lab_report", generate_fhir=False)
    facts = json.loads(result["extracted_data"])
    rows = facts["observations"]
    return {
        "coverage": facts["coverage"],
        "unrecognized": facts["unrecognized"],
        "text": text,
        "rows": rows,
        "patient": facts["patient"] or "",
        "decisions": [None] * len(rows),
        "index": 0,
    }


def coverage_html(state):
    counts = state["coverage"]
    summary = (
        f"<p><strong>{counts['recognized']} results found</strong> · "
        f"{counts['missing_units']} missing or unsupported units · "
        f"{counts['duplicates']} possible duplicates · {counts['unrecognized']} skipped</p>"
    )
    if state["unrecognized"]:
        skipped = "".join(
            f"<li>Page {row['page']}, line {row['line']} · <code>{html.escape(row['source'])}</code>"
            f" · {html.escape(row['reason'])}</li>"
            for row in state["unrecognized"]
        )
        summary += f"<details open><summary>Check these possible omissions before export</summary><ul>{skipped}</ul></details>"
    return summary


def unit_prompt(state, current_unit):
    """Keep the suggestion separate from both the editable field and the saved decision."""
    hidden = gr.update(visible=False)
    if current_unit.strip():
        return "", hidden
    suggestion = suggest_unit(state["rows"], state["decisions"], state["index"])
    if not suggestion:
        return "<p>Check the original report for the unit or hold this row.</p>", hidden
    unit, evidence = suggestion
    references = " and ".join(f"{html.escape(r['test'])} (line {r['line']})" for r in evidence)
    verb = "uses" if len(evidence) == 1 else "use"
    message = (
        f"<p>{references} {verb} <strong>{html.escape(unit)}</strong>. "
        "Verify the unit in the original report before approval. If unsure, hold this row.</p>"
    )
    return message, gr.update(visible=True, value=f"Fill {unit}")


def fill_unit(state, selected, current_unit):
    if not state or selected != state["index"] or current_unit.strip():
        raise gr.Error("Select a row with an empty unit before filling.")
    suggestion = suggest_unit(state["rows"], state["decisions"], selected)
    if not suggestion:
        raise gr.Error("No matching source evidence. Check the report or hold this row.")
    unit, _ = suggestion
    return (
        unit,
        "<p>Suggested unit filled. Verify it against the original before approving.</p>",
        gr.update(visible=False),
        False,
        gr.update(interactive=False),
        "",
        None,
    )


def show_row(state):
    i = state["index"]
    row = state["rows"][i]
    decisions = state["decisions"]
    current = decisions[i] or row
    lines = state["text"].split("\n")
    n = row["line"]
    preview = []
    for pos in range(max(1, n - 4), min(len(lines), n + 4) + 1):
        line = lines[pos - 1]
        content = html.escape(line)
        if pos == n:
            left = row["start"] - (state["text"].rfind("\n", 0, row["start"]) + 1)
            right = left + len(row["source"])
            content = (
                html.escape(line[:left])
                + "<mark>"
                + html.escape(line[left:right])
                + "</mark>"
                + html.escape(line[right:])
            )
        preview.append(f"{pos:>3}   {content}")
    source = coverage_html(state) + '<pre class="ff-source">' + "\n".join(preview) + "</pre>"
    pending = decisions.count(None)
    approved = sum(d is not None and d["action"] == "approve" for d in decisions)
    held = len(decisions) - pending - approved
    summary = f"**{approved} approved** · {held} held · {pending} pending"
    if not pending:
        summary += "  \n" + (
            "Check the name and saved decisions below before export."
            if approved
            else "Approve at least one complete row to export."
        )
    choices = [
        (
            f"Line {r['line']} · {r['test']} · "
            + (("Approved" if d["action"] == "approve" else "Held") if d else "Pending"),
            j,
        )
        for j, (r, d) in enumerate(zip(state["rows"], decisions))
    ]
    code = "Source LOINC " + row["loinc"] if row["loinc"] else "Text only · no code in source"
    hints = [f"<strong>Page {row['page']} · {html.escape(row['test'])}</strong> · {code}"]
    if "duplicate_of" in row:
        hints.append(
            f"<strong>Possible duplicate of line {row['duplicate_of']}.</strong> Approve only if repeated in the report intentionally."
        )
    if row["flag"]:
        hints.append("Source flag · " + html.escape(row["flag"]))
    if row["reference_range"]:
        hints.append("Source range · " + html.escape(row["reference_range"]))
    if current["unit"]:
        hints.append("Check the value and unit against the highlighted result.")
    return (
        state,
        source,
        summary,
        gr.update(choices=choices, value=i),
        current["comparator"] or "=",
        current["value"],
        current["unit"],
        "<br>".join(hints),
        gr.update(interactive=not pending and approved > 0),
        "",
        None,
        *unit_prompt(state, current["unit"]),
    )


def decide(state, action, comparator, value, unit):
    i = state["index"]
    row = state["rows"][i]
    decision = {
        "line": row["line"],
        "source": row["source"],
        "action": action,
        "comparator": "" if comparator == "=" else comparator,
        "value": value.strip(),
        "unit": unit.strip(),
    }
    if action == "approve":
        from .review import validate_measurement

        validate_measurement(decision)
    updated = list(state["decisions"])
    updated[i] = decision
    next_i = next(
        (
            j % len(updated)
            for j in range(i + 1, i + len(updated) + 1)
            if updated[j % len(updated)] is None
        ),
        i,
    )
    return {**state, "index": next_i, "decisions": updated}


def review_alert(message, field=""):
    return (
        f'<div class="ff-validation" role="alert" data-field="{field}">'
        f"{html.escape(message)}</div>"
    )


def measurement_alert(state, unit, error):
    line = state["rows"][state["index"]]["line"]
    if not unit.strip():
        return review_alert(
            f"Line {line} needs a unit. Enter a verified unit or choose Hold and exclude.", "unit"
        )
    if unit.strip() not in UNITS:
        return review_alert(
            f"Unsupported unit on line {line}. Check the spelling and case or hold the row.", "unit"
        )
    return review_alert(f"Line {line} · {error}", "value")


def reviewed_csv(result):
    """Use the validated observations for both formats. Exclude patient and raw source text."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        ["page", "line", "test", "loinc", "comparator", "value", "unit", "reference_range", "flag"]
    )
    approved = (r["original"] for r in result["review"] if r["decision"]["action"] == "approve")
    observations = (
        e["resource"]
        for e in result["fhir_bundle"]["entry"]
        if e["resource"]["resourceType"] == "Observation"
    )
    for row, obs in zip(approved, observations, strict=True):
        quantity = obs["valueQuantity"]
        writer.writerow(
            [
                row["page"],
                row["line"],
                obs["code"]["text"],
                row["loinc"],
                quantity.get("comparator", ""),
                quantity["value"],
                quantity["unit"],
                obs.get("referenceRange", [{}])[0].get("text", ""),
                obs.get("interpretation", [{}])[0].get("text", ""),
            ]
        )
    return stream.getvalue().encode("utf-8-sig")


def export_review(state, patient, confirmed):
    if not confirmed:
        return review_alert("Confirm the synthetic patient name and review every source row."), None
    try:
        result = review_lab(state["text"], state["decisions"], patient)
    except ValueError as exc:
        return review_alert(str(exc)), None
    if not result["success"]:
        return "Validation failed. Check the issues below.", result["validation"]
    payload = json.dumps(result["fhir_bundle"], indent=2, ensure_ascii=False).encode()
    link = base64.b64encode(payload).decode("ascii")
    csv_link = base64.b64encode(reviewed_csv(result)).decode("ascii")
    scope = (
        "Structure and configured profile checked."
        if result["validation"]["profiles_checked"]
        else "Structural checks passed. Profiles unchecked."
    )
    links = (
        f'<a download="reviewed-r4.json" href="data:application/fhir+json;base64,{link}" '
        'class="ff-download">Download reviewed R4 collection</a>'
        f'<a download="reviewed-results.csv" href="data:text/csv;base64,{csv_link}" '
        'class="ff-download ff-csv">Download approved rows (CSV)</a>'
        f"<p>{scope} Terminology unverified.</p>"
    )
    return reviewed_summary(patient, result) + links, result


def create_review_tab(password):
    with gr.Tab("Lab review", elem_id="ff-lab"):
        gr.HTML("""
        <div class="ff-intro">
          <div><h1>Review a lab report</h1>
          <p>Check results against the source, then export approved rows as FHIR R4 or CSV.</p></div>
          <span>
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <rect x="3" y="3" width="18" height="7" rx="2"/><rect x="3" y="14" width="18" height="7" rx="2"/>
              <path d="M7 6.5h1M7 17.5h1"/>
            </svg>
            Rule-based extraction on this server
          </span>
        </div>
        """, padding=False)
        state = gr.State()
        with gr.Row(equal_height=False, elem_classes=["ff-review"]):
            with gr.Column(min_width=290, elem_classes=["ff-card", "ff-report"]):
                with gr.Column(elem_classes=["ff-editor"]) as editor:
                    gr.HTML('<h2 class="ff-step"><span>01</span> Source report</h2>', padding=False)
                    source_text = gr.Textbox(
                        label="Report text",
                        value=SAMPLE,
                        lines=8,
                        max_lines=16,
                        info="Use the sample or paste results for one synthetic patient.",
                        elem_classes=["ff-text"],
                    )
                    with gr.Row(equal_height=False, elem_classes=["ff-actions"]):
                        with gr.Accordion("Use a file instead", open=False, elem_classes=["ff-upload"]):
                            file = gr.File(
                                label="Synthetic file · replaces the text above",
                                type="filepath",
                                file_types=[".txt", ".pdf", ".docx", ".png", ".jpg", ".jpeg"],
                            )
                            gr.Markdown("Local OCR needs Tesseract. Scanned PDFs also need Poppler.")
                        start = gr.Button("Extract lab rows", variant="primary", scale=0, min_width=160)
                    source_feedback = gr.HTML("", elem_classes=["ff-review-feedback"], padding=False)
                with gr.Column(visible=False) as evidence:
                    gr.HTML('<h2 class="ff-step"><span>01</span> Source evidence</h2>', padding=False)
                    source = gr.HTML(padding=False)
                    gr.Markdown(
                        "Compare with the original file. Check for omissions and OCR errors in the extracted text."
                    )
                    with gr.Accordion("Full extracted text", open=False):
                        full_text = gr.Textbox(show_label=False, interactive=False, lines=8)
                    edit = gr.Button("Change report and reset decisions", elem_classes=["ff-reset"])
            with gr.Column(min_width=290, elem_classes=["ff-review-side"]):
                with gr.Column(elem_classes=["ff-card", "ff-instructions"]) as guide:
                    gr.HTML("""
                    <h2 class="ff-step"><span>02</span> Review each row</h2>
                    <div class="ff-guide">
                      <p>Compare the relation, value and unit with the highlighted source line. Approve or hold each result.</p>
                      <aside class="ff-example" aria-label="Built-in sample result">
                        <div class="ff-measurement">
                          <svg class="ff-tube" viewBox="0 0 40 40" aria-hidden="true">
                            <g transform="rotate(32 20 20)">
                              <path d="M14 18q3-2 6 0t6 0v11a6 6 0 0 1-12 0z" fill="#b71c1c"/>
                              <path d="M14 9v20a6 6 0 0 0 12 0V9M14 14h4m-4 5h3m-3 5h4" fill="none" stroke="currentColor"/>
                              <rect x="12" y="4" width="16" height="5" rx="1.5" stroke="currentColor" fill="none"/>
                            </g>
                          </svg>
                          <div><small>Built-in sample</small><strong>Potassium <span>4.2</span></strong></div>
                          <span class="ff-issue">
                            <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 8v5m0 3v.2"/></svg>
                            Missing unit
                          </span>
                        </div>
                        <p>Check the suggested unit against the original. If you can’t verify it, choose <b>Hold and exclude</b>.</p>
                      </aside>
                      <h2 class="ff-step"><span>03</span> Check and download</h2>
                      <p>Approve at least one result and confirm the synthetic name. Held rows stay out of both files.</p>
                      <dl class="ff-formats">
                        <dt>FHIR R4</dt><dd>Patient, approved Observations and DiagnosticReport</dd>
                        <dt>CSV</dt><dd>Approved measurements without the patient name</dd>
                      </dl>
                      <p class="ff-scope">Structural checks cannot verify terminology or clinical accuracy.</p>
                    </div>
                    """, padding=False)
                with gr.Column(visible=False, elem_classes=["ff-card"]) as panel:
                    gr.HTML('<h2 class="ff-step"><span>02</span> Review each row</h2>', padding=False)
                    summary = gr.Markdown(elem_classes=["ff-summary"])
                    picker = gr.Dropdown(label="Review row", choices=[], interactive=True)
                    hint = gr.HTML(padding=False)
                    with gr.Row():
                        comparator = gr.Dropdown(
                            ["=", "<", ">", "<=", ">="],
                            value="=",
                            label="Relation",
                            interactive=True,
                            min_width=80,
                        )
                        value = gr.Textbox(label="Value", interactive=True, min_width=82, elem_id="lab-value")
                        unit = gr.Textbox(label="Unit", interactive=True, min_width=100, elem_id="lab-unit")
                    feedback = gr.HTML("", elem_classes=["ff-review-feedback"], padding=False)
                    with gr.Row(equal_height=False, elem_classes=["ff-suggestion"]):
                        with gr.Column(scale=3, min_width=190):
                            unit_hint = gr.HTML(elem_classes=["ff-caption"], padding=False)
                        fill = gr.Button("Fill unit", visible=False, min_width=125, scale=1)
                    with gr.Row():
                        hold = gr.Button("Hold and exclude", min_width=125, elem_id="lab-hold")
                        approve = gr.Button(
                            "Approve row", variant="primary", min_width=125, elem_id="lab-approve"
                        )
                    gr.HTML("""
                    <div class="ff-keys">
                      <span><kbd>Ctrl</kbd> + <kbd>Enter</kbd> Approve</span>
                      <span><kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>Enter</kbd> Hold</span>
                      <span>Save before switching rows. On Mac, use ⌘ in place of Ctrl.</span>
                    </div>
                    """, padding=False)
        with gr.Column(visible=False, elem_classes=["ff-card"]) as finish:
            gr.HTML('<h2 class="ff-step"><span>03</span> Check and download</h2>', padding=False)
            with gr.Row():
                patient = gr.Textbox(label="Synthetic patient name", interactive=True)
                with gr.Column():
                    confirm = gr.Checkbox(
                        label="I checked the name, completeness and saved decisions against the report."
                    )
                    export = gr.Button(
                        "Check and prepare download", variant="primary", interactive=False, elem_id="lab-export"
                    )
            download = gr.HTML(padding=False)
            with gr.Accordion("Review history, R4 collection and validation results", open=False):
                details = gr.JSON(label="Review result")
        outputs = [
            state,
            source,
            summary,
            picker,
            comparator,
            value,
            unit,
            hint,
            export,
            download,
            details,
            unit_hint,
            fill,
        ]

        async def begin(text, path, access, request: gr.Request):
            blocked = enforce_rate_limit(get_user_id_from_request(request), "process", access)
            if blocked:
                gr.Warning(blocked)
                return {password: gr.update(visible=True)}
            try:
                if path:
                    content = await asyncio.to_thread(Path(path).read_bytes)
                    text, _ = await local_processor.read_text(content, path)
                session = await start_review(text)
            except ValueError as exc:
                return {source_feedback: review_alert(str(exc))}
            except Exception:
                return {source_feedback: review_alert("Could not read the report. Check the file or paste the text.")}
            if not session["rows"]:
                return {
                    state: None,
                    source: coverage_html(session)
                    + "<p>No supported results. Check the report format and extract again.</p>",
                    full_text: text,
                    editor: gr.update(visible=False),
                    evidence: gr.update(visible=True),
                    panel: gr.update(visible=False),
                    finish: gr.update(visible=False),
                    download: "",
                    details: None,
                    confirm: False,
                    source_feedback: "",
                }
            return (
                *show_row(session),
                session["patient"],
                False,
                text,
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=True),
                gr.update(visible=True),
                gr.update(visible=False),
                "",
            )

        def save(action):
            def callback(session, relation, number, units):
                try:
                    updated = decide(session, action, relation, number, units)
                except ValueError as exc:
                    # A raised Gradio error covers every bound output, including the source.
                    # Update only the inline message and invalidate any previous download.
                    return {
                        feedback: measurement_alert(session, units, exc),
                        confirm: False,
                        export: gr.update(interactive=False),
                        download: "",
                        details: None,
                    }
                return (*show_row(updated), False, "")

            return callback

        start.click(
            begin,
            [source_text, file, password],
            outputs + [patient, confirm, full_text, editor, guide, evidence, panel, finish, password, source_feedback],
        )
        edit.click(
            lambda: (
                None,
                gr.update(visible=True),
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                False,
                "",
                None,
                "",
            ),
            outputs=[state, editor, guide, evidence, panel, finish, confirm, download, details, feedback],
        )
        picker.input(
            lambda s, i: (*show_row({**s, "index": i}), False, ""),
            [state, picker],
            outputs + [confirm, feedback],
        )
        for button, action in ((hold, "hold"), (approve, "approve")):
            button.click(
                save(action), [state, comparator, value, unit], outputs + [confirm, feedback],
                show_progress="hidden",
            )
        export.click(export_review, [state, patient, confirm], [download, details])
        invalidate = [confirm, export, download, details]
        fill.click(
            lambda s, i, u: (*fill_unit(s, i, u), ""),
            [state, picker, unit],
            [unit, unit_hint, fill, *invalidate, feedback],
        )
        unit.input(
            lambda s, u: (*unit_prompt(s, u), False, gr.update(interactive=False), "", None, ""),
            [state, unit],
            [unit_hint, fill, *invalidate, feedback],
            trigger_mode="always_last",
            show_progress="hidden",
        )
        for control in (value, comparator):
            control.input(
                lambda: (False, gr.update(interactive=False), "", None, ""),
                outputs=[*invalidate, feedback],
                show_progress="hidden",
            )
        patient.input(lambda: (False, "", None), outputs=[confirm, download, details])
        confirm.input(lambda: ("", None), outputs=[download, details])
