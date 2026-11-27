"""Command line: ``fashion-search build | search | serve | evaluate | track``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table

from fashion_search.config import Settings
from fashion_search.container import ENGINES, build_service, load_artifacts
from fashion_search.domain import SearchResult
from fashion_search.downloads import fetch, fetch_model
from fashion_search.embeddings import load_encoder
from fashion_search.indexer import build_index

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Natural-language search for fashion products.")
console = Console()

ModelOption = Annotated[str | None, typer.Option("--model", help="Embedding model from models.toml (default: minilm).")]


@app.command()
def build(
    dataset: Annotated[Path | None, typer.Option(help="Use a local copy of meta_Amazon_Fashion.jsonl(.gz).")] = None,
    model: ModelOption = None,
    scope: Annotated[str, typer.Option(help="'priced' (default) or 'all' listings.")] = "priced",
    home: Annotated[Path | None, typer.Option(help="Data directory. Defaults to ./data.")] = None,
) -> None:
    """Download what is missing, then build the search index for one embedding model."""
    settings = Settings.from_env(home=home, catalog_scope=scope, model=model)
    _download_model(settings)  # first, so a misconfigured model fails before a long dataset download
    dataset = dataset or _download_dataset(settings)
    manifest = _build_with_progress(settings, dataset)
    console.print(
        f"[green]Index ready[/] for model {settings.model}: {manifest['products']:,} products in {settings.index_dir}"
    )


@app.command()
def search(
    query: Annotated[str, typer.Argument(help='For example: "rain jacket for a 6-year-old under $40"')],
    limit: Annotated[int, typer.Option("--limit", "-n")] = 5,
    engine: Annotated[str, typer.Option(help="'hybrid' (default) or 'keyword' for the baseline.")] = "hybrid",
    model: ModelOption = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print raw JSON.")] = False,
) -> None:
    """Run one query and print the results."""
    settings = Settings.from_env(model=model)
    result = build_service(load_artifacts(settings), settings, ENGINES[engine]).search(query, limit=limit)
    if as_json:
        from fashion_search.api import to_response

        console.print_json(to_response(result, engine).model_dump_json())  # type: ignore[arg-type]
    else:
        _print_result(query, result)


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
    model: ModelOption = None,
) -> None:
    """Start the HTTP API and the demo page."""
    import uvicorn

    from fashion_search.api import create_app

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    console.print(f"Open [bold]http://{host}:{port}[/] for the demo, or /docs for the API.")
    uvicorn.run(create_app(settings=Settings.from_env(model=model)), host=host, port=port, log_level="warning")


@app.command()
def evaluate(
    queries: Annotated[Path, typer.Option(help="Query set with relevance rules.")] = Path("eval/queries.toml"),
    report: Annotated[Path, typer.Option(help="Where to write the Markdown report.")] = Path("docs/evaluation.md"),
    repeats: Annotated[int, typer.Option(help="Timed repetitions per query, for latency percentiles.")] = 20,
    model: ModelOption = None,
) -> None:
    """Compare the keyword baseline against each stage of the semantic pipeline."""
    from fashion_search.evaluation.runner import run_evaluation

    summary = run_evaluation(Settings.from_env(model=model), queries, report, repeats=repeats, log=_log)
    console.print(f"[green]Report written to[/] {report}")
    console.print_json(json.dumps(summary["headline"]))


@app.command()
def track(
    queries: Annotated[Path, typer.Option(help="Query set with relevance rules.")] = Path("eval/queries.toml"),
    versions: Annotated[Path, typer.Option(help="Pipeline versions to compare.")] = Path("eval/versions.toml"),
    models: Annotated[
        str | None, typer.Option(help="Comma-separated models to trial against keyword search, instead of versions.")
    ] = None,
    dashboard: Annotated[Path | None, typer.Option(help="Where to write the stakeholder dashboard.")] = None,
    repeats: Annotated[int, typer.Option(help="Timed repetitions per query.")] = 10,
    mlflow: Annotated[bool, typer.Option("--mlflow/--no-mlflow", help="Log runs to MLflow.")] = True,
) -> None:
    """Score pipeline versions or a model trial, log each run to MLflow, and write the stakeholder dashboard."""
    from fashion_search.evaluation import mlflow_tracking
    from fashion_search.evaluation.dashboard import write_dashboard
    from fashion_search.evaluation.versions import plan_for_models, plan_from_file, provenance, score_versions

    settings = Settings.from_env()
    names = [m.strip() for m in models.split(",") if m.strip()] if models else []
    plan = plan_for_models(names, settings) if names else plan_from_file(versions)
    results = score_versions(settings, queries, plan.versions, repeats=repeats, log=_log)
    record = provenance(settings, queries, plan.source)

    run_id = None
    if mlflow:
        attachments = [queries, settings.index_dir / "manifest.json", *([plan.source] if plan.source else [])]
        run_id = mlflow_tracking.log_runs(results, record, settings, title=plan.title, attachments=attachments)
    path = write_dashboard(
        results, record, dashboard or plan.dashboard, heading=plan.heading, intro=plan.intro, mlflow_run=run_id
    )
    console.print(f"[green]Dashboard written to[/] {path}")
    if run_id:
        mlflow_tracking.attach(settings, run_id, path)
        console.print(f"[green]Logged to MLflow[/] as run {run_id}. Browse with [bold]make mlflow[/].")


# --- Helpers ------------------------------------------------------------------------------


def _log(message: str) -> None:
    console.print(f"[dim]•[/] {message}")


def _download_dataset(settings: Settings) -> Path:
    with _bar(DownloadColumn()) as bar:
        task = bar.add_task("Dataset (224 MB)", total=None)
        return fetch(
            settings.dataset_url,
            settings.dataset_path,
            settings.dataset_sha256,
            lambda done, total: bar.update(task, completed=done, total=total or None),
        )


def _download_model(settings: Settings) -> None:
    spec = settings.model_spec
    folder = spec.directory(settings.home)
    if spec.url is None:
        if not (folder / "model.onnx").exists():
            raise typer.BadParameter(f"Model {spec.name!r} expects model.onnx and tokenizer.json in {folder}")
        return
    with _bar(DownloadColumn()) as bar:
        task = bar.add_task(f"Embedding model {spec.name}", total=None)
        fetch_model(
            spec.url,
            folder,
            str(spec.sha256),
            lambda done, total: bar.update(task, completed=done, total=total or None),
        )


def _build_with_progress(settings: Settings, dataset: Path) -> dict[str, Any]:
    with _bar(MofNCompleteColumn(), TimeRemainingColumn()) as bar:
        task = bar.add_task("Embedding products", total=None)
        return build_index(
            dataset,
            load_encoder(settings.model_spec, settings.home),
            settings.index_dir,
            model=settings.model,
            scope=settings.catalog_scope,
            log=_log,
            progress=lambda done, total: bar.update(task, completed=done, total=total),
        )


def _print_result(query: str, result: SearchResult) -> None:
    parsed = result.query
    understood = " · ".join(parsed.notes) or "no constraints"
    console.print(f"\n[bold]{query}[/]")
    console.print(
        f"[dim]Understood:[/] {understood}  [dim]Searching for:[/] {parsed.text!r}  [dim]({result.took_ms:.0f} ms)[/]\n"
    )
    table = Table(header_style="bold", pad_edge=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Price", justify="right")
    table.add_column("Rating", justify="right")
    table.add_column("Product", overflow="fold", max_width=70)
    table.add_column("Why", style="dim", max_width=28)
    for position, hit in enumerate(result.hits, start=1):
        p = hit.product
        table.add_row(
            str(position),
            f"${p.price:,.2f}" if p.price is not None else "n/a",
            f"{p.rating:.1f} ({p.rating_count:,})" if p.rating is not None else "",
            p.title,
            ", ".join(f"{name} #{rank}" for name, rank in hit.ranks.items()),
        )
    console.print(table)
    if not result.hits:
        console.print("[yellow]No products match those constraints.[/]")


def _bar(*columns: Any) -> Progress:
    return Progress(TextColumn("{task.description}"), BarColumn(), *columns, console=console, transient=True)


if __name__ == "__main__":
    app()
