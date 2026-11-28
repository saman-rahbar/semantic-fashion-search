"""Record evaluation runs in MLflow, so every result can be found, compared and reproduced.

One parent run per command, with a nested run per version or model. Metric names are
grouped so MLflow's charts read on their own: ``customer/`` for what a shopper notices,
``quality/`` for ranking metrics, ``speed/`` for latency. Every run carries a short written
summary, which MLflow shows as its description, and the stakeholder dashboard is
attached to the parent run. Runs live in a local SQLite file, so no server is needed.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from typing import Any

from fashion_search.config import Settings
from fashion_search.evaluation.kpis import KPIS
from fashion_search.evaluation.runner import K
from fashion_search.evaluation.versions import VersionResult

EXPERIMENT = "semantic-fashion-search"
NOTE = "mlflow.note.content"  # the tag MLflow displays as a run's description


class TrackingUnavailableError(RuntimeError):
    pass


def log_runs(
    results: Sequence[VersionResult],
    provenance: dict[str, str],
    settings: Settings,
    *,
    title: str,
    attachments: Sequence[Path] = (),
) -> str:
    """Log a parent run with one nested run per result. Returns the parent run id."""
    mlflow = _connect(settings)
    experiment_id = _experiment_id(mlflow, settings)
    reference = results[0]
    with mlflow.start_run(experiment_id=experiment_id, run_name=f"{title} @ {provenance['git_commit']}") as parent:
        mlflow.set_tags({**provenance, NOTE: _parent_note(results, title)})
        mlflow.log_params(_shared_params(settings, provenance))
        for path in attachments:
            if path.exists():
                mlflow.log_artifact(str(path))
        for result in results:
            run_name = f"{result.version.label} {result.version.title}"
            with mlflow.start_run(experiment_id=experiment_id, run_name=run_name, nested=True) as run:
                mlflow.set_tags({**provenance, **_run_tags(result), NOTE: _run_note(result, reference)})
                mlflow.log_params(_run_params(result, settings, provenance))
                mlflow.log_metrics(metric_values(result))
                mlflow.log_dict({"queries": [asdict(o) for o in result.outcomes]}, "per_query.json")
                result.run_id = run.info.run_id
        return str(parent.info.run_id)


def attach(settings: Settings, run_id: str, path: Path) -> None:
    """Add a file to a run that has already finished, such as the dashboard written after logging."""
    _connect(settings).MlflowClient().log_artifact(run_id, str(path))


def metric_values(result: VersionResult) -> dict[str, float]:
    e = result.engineering
    metrics = {f"customer/{key}": float(value) for key, value in result.kpis.items()}
    metrics |= {
        "quality/ndcg_at_10": e["ndcg_at_10"],
        "quality/precision_at_10": e["precision_at_10"],
        "quality/distinct_precision_at_10": e["distinct_precision_at_10"],
        "quality/repeats_per_page": e["near_duplicates_per_page"],
        "speed/p50_ms": e["latency_p50_ms"],
        "speed/p95_ms": e["latency_p95_ms"],
    }
    metrics |= {f"quality/ndcg_{category}": v for category, v in e["by_category"].items()}
    if e["constraints_met"] is not None:
        metrics["quality/constraints_met_pct"] = round(100 * e["constraints_met"], 1)
    return {name: float(value) for name, value in metrics.items()}


def _connect(settings: Settings) -> ModuleType:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        mlflow = importlib.import_module("mlflow")
    except ImportError as exc:
        raise TrackingUnavailableError(
            "MLflow is not installed. Run `uv sync --extra tracking` or `pip install -e '.[tracking]'`."
        ) from exc
    store = (settings.home / "mlflow").resolve()
    store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{store / 'mlflow.db'}")
    return mlflow


def _experiment_id(mlflow: ModuleType, settings: Settings) -> str:
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment:
        return str(experiment.experiment_id)
    artifacts = (settings.home / "mlflow" / "artifacts").resolve().as_uri()
    return str(mlflow.create_experiment(EXPERIMENT, artifact_location=artifacts))


def _shared_params(settings: Settings, provenance: dict[str, str]) -> dict[str, Any]:
    return {
        "rrf_k": settings.rrf_k,
        "candidates": settings.candidates,
        "duplicate_threshold": settings.duplicate_threshold,
        "catalog_scope": provenance["catalog_scope"],
        "top_k": K,
    }


def _run_params(result: VersionResult, settings: Settings, provenance: dict[str, str]) -> dict[str, Any]:
    """The defaults, overridden by what this version pinned, so the run records what it actually ran with."""
    v = result.version
    return {
        **_shared_params(settings, provenance),
        **v.settings,
        "version": v.version,
        "variant": v.variant,
        "model": result.model,
        "embedded_text": v.embedded_text,
    }


def _run_tags(result: VersionResult) -> dict[str, str]:
    return {"version": result.version.version, "model": result.model, "variant": result.version.variant}


def _run_note(result: VersionResult, reference: VersionResult) -> str:
    v = result.version
    lines = [
        f"**{v.label} · {v.title}**",
        "",
        v.change,
        "",
        f"Pipeline `{v.variant}` · model `{result.model}` · embeds `{v.embedded_text}`",
        "",
        f"| Customer measure | This run | {reference.version.title} |",
        "|---|---:|---:|",
    ]
    for kpi in KPIS:
        lines.append(
            f"| {kpi.label} | {_show(result.kpis[kpi.key], kpi.unit)} | {_show(reference.kpis[kpi.key], kpi.unit)} |"
        )
    ndcg, ref_ndcg = result.engineering["ndcg_at_10"], reference.engineering["ndcg_at_10"]
    lines += ["", f"Quality score (nDCG@10): **{ndcg:.3f}**, against {ref_ndcg:.3f}."]
    return "\n".join(lines)


def _parent_note(results: Sequence[VersionResult], title: str) -> str:
    lines = [
        f"**{title.capitalize()}**: {len(results)} runs on the same test queries. "
        "The stakeholder dashboard is attached as an artifact.",
        "",
        "| Run | Model | Good match in top 3 | Budget and age honoured | Dead ends | nDCG@10 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        k = r.kpis
        cells = [
            f"{r.version.label} {r.version.title}",
            r.model,
            f"{k['good_match_top3_pct']:.0f}%",
            f"{k['requests_honoured_pct']:.0f}%",
            f"{k['dead_end_searches_pct']:.0f}%",
            f"{r.engineering['ndcg_at_10']:.3f}",
        ]
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def _show(value: float, unit: str) -> str:
    if unit == "%":
        return f"{value:.0f}%"
    if unit == "ms":
        return f"{value:.1f} ms"
    return f"{value:.2f} {unit}"
