"""Write the stakeholder dashboard: one self-contained HTML page with the results baked in.

The page opens straight from disk or from the repository, needs no server, and shows the
same runs that were logged to MLflow, translated into customer measures.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from fashion_search.evaluation.kpis import KPIS, LATENCY_BUDGET_MS, describe
from fashion_search.evaluation.versions import VersionResult

TEMPLATE = Path(__file__).with_name("dashboard_template.html")
_DATA_MARKER = "/*__DASHBOARD_DATA__*/null"


def write_dashboard(
    results: Sequence[VersionResult],
    provenance: dict[str, str],
    path: Path,
    *,
    heading: str,
    intro: str,
    mlflow_run: str | None,
) -> Path:
    data = {
        "heading": heading,
        "intro": intro,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "latency_budget_ms": LATENCY_BUDGET_MS,
        "provenance": {**provenance, "mlflow_parent_run": mlflow_run or "not logged"},
        "kpis": [describe(k) for k in KPIS],
        "versions": [
            {
                **asdict(r.version),
                "label": r.version.label,
                "model": r.model,
                "run_id": r.run_id,
                "kpis": r.kpis,
                "engineering": r.engineering,
            }
            for r in results
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE.read_text(encoding="utf-8").replace(_DATA_MARKER, json.dumps(data)), encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path
