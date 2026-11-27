"""What to compare: the pipeline versions in eval/versions.toml, or a quick trial of models.

Each version is rebuilt from its description alone (variant, embedding model, what the
model reads, any settings it pins), which is what makes an old result reproducible
without an old copy of the code.
"""

from __future__ import annotations

import platform
import subprocess
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from fashion_search import __version__
from fashion_search.catalog import document_text
from fashion_search.config import Settings
from fashion_search.container import (
    BASELINE_VARIANT,
    DEFAULT_VARIANT,
    VARIANTS,
    Artifacts,
    build_service,
    load_artifacts,
)
from fashion_search.downloads import sha256_of
from fashion_search.evaluation.judgments import load_queries
from fashion_search.evaluation.kpis import customer_kpis
from fashion_search.evaluation.runner import Outcome, aggregate, count_relevant, latency_summary, run_queries
from fashion_search.indexer import IndexPaths
from fashion_search.model_registry import get_model

Log = Callable[[str], None]
EMBEDDED_TEXTS = ("title", "title+bullets")


@dataclass(frozen=True)
class PipelineVersion:
    version: str
    title: str
    change: str
    variant: str
    model: str | None = None  # None means the model named in Settings
    embedded_text: str = "title"
    settings: dict[str, float | int] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"v{self.version}" if self.version[:1].isdigit() else self.version


@dataclass
class VersionResult:
    version: PipelineVersion
    model: str
    engineering: dict[str, Any]
    kpis: dict[str, float]
    outcomes: list[Outcome]
    run_id: str | None = None


@dataclass(frozen=True)
class Plan:
    """A set of runs to compare, and how to present them."""

    title: str
    heading: str
    intro: str
    versions: list[PipelineVersion]
    dashboard: Path
    source: Path | None = None  # the versions file, when there is one


def plan_from_file(path: Path) -> Plan:
    versions = load_versions(path)
    return Plan(
        title="pipeline versions",
        heading="Search quality, version by version",
        intro=(
            f"{len(versions)} versions of the search pipeline, scored on the same test searches. "
            f"{versions[0].label} is plain keyword search; {versions[-1].label} is what ships."
        ),
        versions=versions,
        dashboard=Path("docs/dashboard.html"),
        source=path,
    )


def plan_for_models(models: Sequence[str], settings: Settings) -> Plan:
    return Plan(
        title="model trial",
        heading=f"Model trial: {', '.join(models)}",
        intro=(
            "The shipped pipeline run once per embedding model, scored on the same test searches as keyword "
            "search. Serve the winner with FASHION_SEARCH_MODEL=<name>."
        ),
        versions=model_trial(models, settings),
        dashboard=Path("docs/model-trial.html"),
    )


def load_versions(path: Path) -> list[PipelineVersion]:
    versions = [PipelineVersion(**entry) for entry in tomllib.loads(path.read_text(encoding="utf-8"))["version"]]
    known_settings = {f.name for f in fields(Settings)}
    for v in versions:
        if v.variant not in VARIANTS:
            raise ValueError(f"Version {v.version}: unknown variant {v.variant!r}")
        if v.embedded_text not in EMBEDDED_TEXTS:
            raise ValueError(f"Version {v.version}: embedded_text must be one of {EMBEDDED_TEXTS}")
        if unknown := set(v.settings) - known_settings:
            raise ValueError(f"Version {v.version}: unknown settings {sorted(unknown)}")
    return versions


def model_trial(models: Sequence[str], settings: Settings) -> list[PipelineVersion]:
    """The keyword baseline, then the shipped pipeline once with each model."""
    baseline = PipelineVersion("baseline", "Keyword search", "BM25 over the words the shopper typed.", BASELINE_VARIANT)
    trials = [
        PipelineVersion(
            version=name,
            title=f"Model {name}",
            change=get_model(name, settings.models_file).description or f"The shipped pipeline with {name}.",
            variant=DEFAULT_VARIANT,
            model=name,
        )
        for name in models
    ]
    return [baseline, *trials]


def score_versions(
    settings: Settings, queries_path: Path, versions: Sequence[PipelineVersion], *, repeats: int = 10, log: Log = print
) -> list[VersionResult]:
    specs = load_queries(queries_path)
    loaded: dict[tuple[str, str], Artifacts] = {}
    totals: dict[str, int] = {}  # every model shares one catalog, so this is counted once
    results = []
    for version in versions:
        model = version.model or settings.model
        key = (model, version.embedded_text)
        if key not in loaded:
            loaded[key] = _load(settings, model, version.embedded_text, log)
        artifacts = loaded[key]
        totals = totals or count_relevant(specs, artifacts.products)

        log(f"Scoring {version.label}: {version.title}")
        version_settings = replace(settings, model=model, **version.settings)  # type: ignore[arg-type]
        service = build_service(artifacts, version_settings, version.variant)
        outcomes, latency = run_queries(service, version.variant, specs, totals, repeats=repeats)
        engineering = {**aggregate(outcomes), **latency_summary(latency)}
        results.append(VersionResult(version, model, engineering, customer_kpis(outcomes, latency), outcomes))
    return results


def provenance(settings: Settings, queries_path: Path, versions_path: Path | None = None) -> dict[str, str]:
    """What a result depends on: code, data, catalog, test set and machine."""
    manifest = IndexPaths(settings.index_dir).read_manifest()
    record = {
        "package_version": __version__,
        "git_commit": _git_commit(),
        "dataset_sha256": str(manifest["dataset"]["sha256"]),
        "catalog_sha256": str(manifest["catalog_sha256"]),
        "catalog_products": str(manifest["products"]),
        "catalog_scope": str(manifest["scope"]),
        "models_built": ", ".join(sorted(manifest["models"])),
        "query_set_sha256": sha256_of(queries_path),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
    }
    if versions_path is not None:
        record["versions_file_sha256"] = sha256_of(versions_path)
    return record


def _load(settings: Settings, model: str, embedded_text: str, log: Log) -> Artifacts:
    artifacts = load_artifacts(replace(settings, model=model))
    if embedded_text == "title":
        return artifacts
    return replace(artifacts, vectors=_title_and_bullet_vectors(settings, artifacts, log))


def _title_and_bullet_vectors(settings: Settings, artifacts: Artifacts, log: Log) -> np.ndarray:
    """Embeddings of title plus bullet points, for versions that predate title-only embedding."""
    paths = IndexPaths(settings.index_dir)
    cache = paths.root / "vectors" / f"{artifacts.model}.title+bullets.npy"
    if cache.exists() and cache.stat().st_mtime >= paths.vectors(artifacts.model).stat().st_mtime:
        cached: np.ndarray = np.load(cache)
        return cached
    log("Embedding title + bullet points for the older versions (about two minutes, cached afterwards)")
    vectors = artifacts.encoder.encode_documents([document_text(p) for p in artifacts.products])
    np.save(cache, vectors)
    return vectors


def _git_commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True, timeout=5).stdout.strip()

    try:
        commit = git("rev-parse", "--short", "HEAD")
        return f"{commit}-dirty" if git("status", "--porcelain", "--untracked-files=no") else commit
    except (OSError, subprocess.SubprocessError):
        return "unknown"
