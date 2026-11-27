"""Command-line entry point: ``fashion-search build | search | serve | evaluate``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from fashion_search.config import Settings
from fashion_search.container import BASELINE_VARIANT, DEFAULT_VARIANT, build_service, load_artifacts
from fashion_search.downloads import fetch, fetch_model
from fashion_search.embeddings import OnnxEncoder
from fashion_search.indexer import build_index

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Natural-language search for fashion products.")
console = Console()

ENGINES = {"hybrid": DEFAULT_VARIANT, "keyword": BASELINE_VARIANT}


@app.command()
def build(
    dataset: Annotated[Path | None, typer.Option(help="Use a local copy of meta_Amazon_Fashion.jsonl(.gz).")] = None,
    scope: Annotated[str, typer.Option(help="'priced' (default) or 'all' listings.")] = "priced",
    home: Annotated[Path | None, typer.Option(help="Data directory. Defaults to ./data.")] = None,
) -> None:
    """Download the dataset and model if needed, then build the search index."""
    settings = Settings.from_env(home=home, catalog_scope=scope)

    with _download_bar() as bar:
        if dataset is None:
            task = bar.add_task("Dataset (224 MB)", total=None)
            dataset = fetch(
                settings.dataset_url,
                settings.dataset_path,
                settings.dataset_sha256,
                lambda done, total: bar.update(task, completed=done, total=total or None),
            )
        task = bar.add_task("Embedding model (83 MB)", total=None)
        fetch_model(
            settings.model_url,
            settings.model_dir,
            settings.model_sha256,
            lambda done, total: bar.update(task, completed=done, total=total or None),
        )

    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
    ) as bar:
        task = bar.add_task("Embedding products", total=None)
        manifest = build_index(
            dataset,
            OnnxEncoder(settings.model_dir),
            settings.index_dir,
            scope=settings.catalog_scope,
            log=lambda message: console.print(f"[dim]•[/] {message}"),
            progress=lambda done, total: bar.update(task, completed=done, total=total),
        )
    console.print(f"[green]Index ready[/] with {manifest['products']:,} products in {settings.index_dir}")


@app.command()
def search(
    query: Annotated[str, typer.Argument(help='For example: "rain jacket for a 6-year-old under $40"')],
    limit: Annotated[int, typer.Option("--limit", "-n")] = 5,
    engine: Annotated[str, typer.Option(help="'hybrid' (default) or 'keyword' for the baseline.")] = "hybrid",
    as_json: Annotated[bool, typer.Option("--json", help="Print raw JSON.")] = False,
) -> None:
    """Run one query and print the results."""
    settings = Settings.from_env()
    service = build_service(load_artifacts(settings), settings, ENGINES[engine])
    result = service.search(query, limit=limit)

    if as_json:
        from fashion_search.api import to_response

        console.print_json(to_response(result, engine).model_dump_json())  # type: ignore[arg-type]
        return

    parsed = result.query
    understood = " · ".join(parsed.notes) or "no constraints"
    console.print(f"\n[bold]{query}[/]")
    console.print(
        f"[dim]Understood:[/] {understood}  [dim]Searching for:[/] {parsed.text!r}  [dim]({result.took_ms:.0f} ms)[/]\n"
    )
    table = Table(show_lines=False, header_style="bold", pad_edge=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Price", justify="right")
    table.add_column("Rating", justify="right")
    table.add_column("Product", overflow="fold", max_width=70)
    table.add_column("Why", style="dim", max_width=28)
    for position, hit in enumerate(result.hits, start=1):
        p = hit.product
        why = ", ".join(f"{k} #{v}" for k, v in hit.ranks.items())
        table.add_row(
            str(position),
            f"${p.price:,.2f}" if p.price is not None else "n/a",
            f"{p.rating:.1f} ({p.rating_count:,})" if p.rating is not None else "",
            p.title,
            why,
        )
    console.print(table)
    if not result.hits:
        console.print("[yellow]No products match those constraints.[/]")


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    """Start the HTTP API and the demo page."""
    import uvicorn

    from fashion_search.api import create_app

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    console.print(f"Open [bold]http://{host}:{port}[/] for the demo, or /docs for the API.")
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")


@app.command()
def evaluate(
    queries: Annotated[Path, typer.Option(help="Query set with relevance rules.")] = Path("eval/queries.toml"),
    report: Annotated[Path, typer.Option(help="Where to write the Markdown report.")] = Path("docs/evaluation.md"),
    repeats: Annotated[int, typer.Option(help="Timed repetitions per query, for latency percentiles.")] = 20,
) -> None:
    """Compare the keyword baseline against each stage of the semantic pipeline."""
    from fashion_search.evaluation.runner import run_evaluation

    settings = Settings.from_env()
    summary = run_evaluation(settings, queries, report, repeats=repeats, log=lambda m: console.print(f"[dim]•[/] {m}"))
    console.print(f"[green]Report written to[/] {report}")
    console.print_json(json.dumps(summary["headline"]))


@app.command()
def track(
    queries: Annotated[Path, typer.Option(help="Query set with relevance rules.")] = Path("eval/queries.toml"),
    versions: Annotated[Path, typer.Option(help="Pipeline versions to compare.")] = Path("eval/versions.toml"),
    dashboard: Annotated[Path, typer.Option(help="Where to write the stakeholder dashboard.")] = Path(
        "docs/dashboard.html"
    ),
    repeats: Annotated[int, typer.Option(help="Timed repetitions per query.")] = 10,
    mlflow: Annotated[bool, typer.Option("--mlflow/--no-mlflow", help="Log runs to MLflow.")] = True,
) -> None:
    """Score every pipeline version, log each to MLflow, and write the stakeholder dashboard."""
    from fashion_search.evaluation import tracking

    settings = Settings.from_env()
    log = lambda m: console.print(f"[dim]•[/] {m}")  # noqa: E731
    results = tracking.score_versions(settings, queries, tracking.load_versions(versions), repeats=repeats, log=log)
    prov = tracking.provenance(settings, queries, versions)
    parent = None
    if mlflow:
        attachments = [queries, versions, settings.index_dir / "manifest.json", Path("docs/evaluation.md")]
        parent = tracking.log_to_mlflow(results, prov, settings, attachments)
        store = (settings.home / "mlflow" / "mlflow.db").resolve()
        console.print(f"[green]Logged to MLflow[/] (run {parent}). Browse with:")
        console.print(f"  mlflow ui --backend-store-uri sqlite:///{store}")
    path = tracking.write_dashboard(results, prov, dashboard, parent)
    console.print(f"[green]Dashboard written to[/] {path}")


def _download_bar() -> Progress:
    return Progress(TextColumn("{task.description}"), BarColumn(), DownloadColumn(), console=console, transient=True)


if __name__ == "__main__":
    app()
