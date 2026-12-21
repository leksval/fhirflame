"""Fixed synthetic smoke benchmark. Measure row matching before any reviewer edits."""

import json
import os
import sys
from collections import Counter
from pathlib import Path


def cases():
    for style in ("colon", "table", "multi-page"):
        for i in range(10):
            # Reference facts are independent of extraction and mapping code.
            rows = [
                ("Sodium", "", str(135 + i), "mmol/L"),
                ("Potassium", "", f"4.{i}", "" if i % 2 == 0 else "mmol/L"),
                ("Glucose", "<" if i % 3 == 0 else "", str(90 + i), "mg/dL"),
                ("Glucose", "", str(100 + i), "mg/dL"),
            ]
            lines = ["LABORATORY REPORT", "Patient: Alex Example"]
            for j, (name, cmp, value, unit) in enumerate(rows):
                if style == "multi-page" and j == 2:
                    lines.extend(["", "[PAGE 2]"])
                if style == "table":
                    lines.append(f"{name}\t{cmp}{value}\t{unit}")
                else:
                    lines.append(f"{name}: {cmp}{value} {unit}".rstrip())
            yield style, "\n".join(lines), rows


def benchmark():
    from src.review import extract

    summary = {}
    for layout, text, expected in cases():
        actual = [
            (r["test"], r["comparator"], r["value"], r["unit"]) for r in extract(text)["observations"]
        ]
        common = Counter(expected) & Counter(actual)
        counts = summary.setdefault(layout, Counter())
        counts.update(
            reports=1,
            expected=len(expected),
            emitted=len(actual),
            exact=sum(common.values()),
            missing_units=sum(not r[3] for r in actual),
        )
    for counts in summary.values():
        counts["precision"] = counts["exact"] / counts["emitted"] if counts["emitted"] else None
        counts["recall"] = counts["exact"] / counts["expected"]
    return summary


if __name__ == "__main__":
    os.environ.update(
        PYTHON_DOTENV_DISABLED="1",
        DISABLE_LANGFUSE="true",
        USE_REAL_OLLAMA="false",
        FHIRFLAME_ALLOW_CLOUD="false",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    scores = benchmark()
    print(json.dumps(scores, indent=2))
    if "--check" in sys.argv and (
        set(scores) != {"colon", "table", "multi-page"}
        or any(
            row["reports"] != 10
            or row["missing_units"] != 5
            or not (row["exact"] == row["expected"] == row["emitted"] == 40)
            for row in scores.values()
        )
    ):
        raise SystemExit("Synthetic lab benchmark changed. Check missing, extra or altered rows.")
