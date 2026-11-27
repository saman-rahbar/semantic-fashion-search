"""Score every pipeline version, log each one to MLflow, and write the stakeholder dashboard.

Each MLflow run records what is needed to reproduce it: the configuration, the
checksums of the dataset, model and query set, and the git commit. Runs live in a
local SQLite store under ``data/mlflow``, so no tracking server is required.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from fashion_search import __version__
from fashion_search.catalog import document_text
from fashion_search.config import Settings
from fashion_search.container import VARIANTS, Artifacts, build_service, load_artifacts
from fashion_search.downloads import sha256_of
from fashion_search.evaluation.judgments import load_queries
from fashion_search.evaluation.kpis import KPIS, LATENCY_BUDGET_MS, customer_kpis
from fashion_search.evaluation.runner import K, Outcome, aggregate, count_relevant, score_query
from fashion_search.indexer import IndexPaths

EXPERIMENT = "semantic-fashion-search"
TEMPLATE = Path(__file__).with_name("dashboard_template.html")
_DATA_MARKER = "/*__DASHBOARD_DATA__*/null"


class TrackingUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class PipelineVersion:
    version: str
    title: str
    change: str
    variant: str
    embedded_text: str = "title"
    settings: dict[str, float | int] = field(default_factory=dict)


@dataclass
class VersionResult:
    version: PipelineVersion
    engineering: dict[str, object]
    kpis: dict[str, float]
    outcomes: list[Outcome]
    run_id: str | None = None


def load_versions(path: Path) -> list[PipelineVersion]:
    entries = tomllib.loads(path.read_text(encoding="utf-8"))["version"]
    versions = [PipelineVersion(**entry) for entry in entries]
    for v in versions:
        if v.variant not in VARIANTS:
            raise ValueError(f"Version {v.version}: unknown variant {v.variant!r}")
        if v.embedded_text not in {"title", "title+bullets"}:
            raise ValueError(f"Version {v.version}: embedded_text must be 'title' or 'title+bullets'")
        unknown = set(v.settings) - {f.name for f in fields(Settings)}
        if unknown:
            raise ValueError(f"Version {v.version}: unknown settings {sorted(unknown)}")
    return versions


def score_versions(
    settings: Settings,
    queries_path: Path,
    versions: Sequence[PipelineVersion],
    *,
    repeats: int = 10,
    log: Callable[[str], None] = print,
) -> list[VersionResult]:
    artifacts = load_artifacts(settings)
    specs = load_queries(queries_path)
    totals = count_relevant(specs, artifacts.products)
    vector_sets = {"title": artifacts}
    if any(v.embedded_text == "title+bullets" for v in versions):
        vector_sets["title+bullets"] = replace(artifacts, vectors=_title_and_bullet_vectors(settings, artifacts, log))

    results = []
    for version in versions:
        log(f"Scoring v{version.version}: {version.title}")
        version_settings = replace(settings, **version.settings)  # type: ignore[arg-type]
        service = build_service(vector_sets[version.embedded_text], version_settings, version.variant)
        outcomes = [score_query(version.variant, s, service.search(s.text, limit=K), totals[s.id]) for s in specs]
        latency = [service.search(s.text, limit=K).took_ms for _ in range(repeats) for s in specs]
        engineering = aggregate(outcomes)
        engineering["latency_p50_ms"] = round(float(np.percentile(latency, 50)), 2)
        engineering["latency_p95_ms"] = round(float(np.percentile(latency, 95)), 2)
        results.append(VersionResult(version, engineering, customer_kpis(outcomes, latency), outcomes))
    return results


def provenance(settings: Settings, queries_path: Path, versions_path: Path) -> dict[str, str]:
    manifest = json.loads(IndexPaths(settings.index_dir).manifest.read_text(encoding="utf-8"))
    return {
        "package_version": __version__,
        "git_commit": _git_commit(),
        "dataset_sha256": str(manifest["dataset"]["sha256"]),
        "model": str(manifest["model"]["name"]),
        "model_archive_sha256": settings.model_sha256,
        "query_set_sha256": sha256_of(queries_path),
        "versions_file_sha256": sha256_of(versions_path),
        "index_built_at": str(manifest["built_at"]),
        "catalog_products": str(manifest["products"]),
        "catalog_scope": str(manifest["scope"]),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
    }


def log_to_mlflow(
    results: Sequence[VersionResult],
    prov: dict[str, str],
    settings: Settings,
    attachments: Sequence[Path] = (),
) -> str:
    """Log one parent run with a nested run per version. Returns the parent run id."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
    except ImportError as exc:
        raise TrackingUnavailableError(
            "MLflow is not installed. Run `uv sync --extra tracking` or `pip install -e '.[tracking]'`."
        ) from exc

    store = (settings.home / "mlflow").resolve()
    store.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{store / 'mlflow.db'}")
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else mlflow.create_experiment(EXPERIMENT, artifact_location=(store / "artifacts").as_uri())
    )

    shared_params = {
        "rrf_k": settings.rrf_k,
        "candidates": settings.candidates,
        "duplicate_threshold": settings.duplicate_threshold,
        "catalog_scope": prov["catalog_scope"],
        "model": prov["model"],
        "top_k": K,
    }
    with mlflow.start_run(experiment_id=experiment_id, run_name=f"versions @ {prov['git_commit']}") as parent:
        mlflow.set_tags(prov)
        mlflow.log_params(shared_params)
        for path in attachments:
            if path.exists():
                mlflow.log_artifact(str(path))
        for result in results:
            v = result.version
            with mlflow.start_run(experiment_id=experiment_id, run_name=f"v{v.version} {v.title}", nested=True) as run:
                mlflow.set_tags({**prov, "version": v.version, "change": v.change})
                # The version's own settings override the defaults, so the run records what it ran with.
                params = {**shared_params, **v.settings}
                mlflow.log_params(
                    {**params, "version": v.version, "variant": v.variant, "embedded_text": v.embedded_text}
                )
                mlflow.log_metrics(_flat_metrics(result))
                mlflow.log_dict({"queries": [asdict(o) for o in result.outcomes]}, "per_query.json")
                result.run_id = run.info.run_id
        return str(parent.info.run_id)


def write_dashboard(results: Sequence[VersionResult], prov: dict[str, str], path: Path, parent_run: str | None) -> Path:
    data = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "latency_budget_ms": LATENCY_BUDGET_MS,
        "provenance": {**prov, "mlflow_parent_run": parent_run or "not logged"},
        "kpis": [asdict(k) for k in KPIS],
        "versions": [
            {
                **asdict(r.version),
                "run_id": r.run_id,
                "kpis": r.kpis,
                "engineering": r.engineering,
            }
            for r in results
        ],
    }
    html = TEMPLATE.read_text(encoding="utf-8").replace(_DATA_MARKER, json.dumps(data))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _flat_metrics(result: VersionResult) -> dict[str, float]:
    metrics = {f"kpi_{k}": float(v) for k, v in result.kpis.items()}
    for key, value in result.engineering.items():
        if isinstance(value, dict):
            metrics.update({f"ndcg_{c}": float(x) for c, x in value.items()})
        elif isinstance(value, int | float):
            metrics[key] = float(value)
    return metrics


def _title_and_bullet_vectors(settings: Settings, artifacts: Artifacts, log: Callable[[str], None]) -> np.ndarray:
    """Embeddings of title plus bullet points, cached next to the index they belong to."""
    paths = IndexPaths(settings.index_dir)
    cache = paths.root / "vectors.title+bullets.npy"
    if cache.exists() and cache.stat().st_mtime >= paths.manifest.stat().st_mtime:
        cached: np.ndarray = np.load(cache)
        return cached
    log("Embedding title + bullet points for the older versions (about two minutes, cached afterwards)")
    vectors = artifacts.encoder.encode([document_text(p) for p in artifacts.products])
    np.save(cache, vectors)
    return vectors


def _git_commit() -> str:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        return f"{commit}-dirty" if dirty else commit
    except (OSError, subprocess.SubprocessError):
        return "unknown"
