"""Portable dashboard. Only timestamps and numeric aggregates enter this template."""

import json
from pathlib import Path


def render(out, destination):
    rows = [
        [
            r.ts.strftime("%Y-%m-%d %H"),
            int(r.fold),
            int(r.actual),
            round(r.model, 4),
            float(r.weekly),
            float(r.previous),
        ]
        for r in out.itertuples()
    ]

    html = Path(__file__).with_name("explore.html").read_text(encoding="utf-8")
    destination.write_text(
        html.replace(
            '"__DATA__"', json.dumps(rows, separators=(",", ":"), allow_nan=False)
        ),
        encoding="utf-8",
    )
