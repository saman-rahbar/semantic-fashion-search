"""HTTP interface: a JSON search endpoint, a health check and the demo web page."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from fashion_search.config import Settings
from fashion_search.container import BASELINE_VARIANT, DEFAULT_VARIANT, build_service, load_artifacts
from fashion_search.indexer import IndexPaths
from fashion_search.models import Hit, SearchResult
from fashion_search.service import SearchService

log = logging.getLogger("fashion_search")

WEB_DIR = Path(__file__).parent / "web"
Engine = Literal["hybrid", "keyword"]
ENGINE_VARIANTS: dict[str, str] = {"hybrid": DEFAULT_VARIANT, "keyword": BASELINE_VARIANT}


class Interpretation(BaseModel):
    search_text: str
    min_price: float | None
    max_price: float | None
    audiences: list[str] | None
    notes: list[str]


class Explanation(BaseModel):
    keyword_rank: int | None
    semantic_rank: int | None
    matched_terms: list[str]


class ProductOut(BaseModel):
    id: str
    title: str
    price: float | None
    rating: float | None
    rating_count: int
    store: str | None
    audience: str
    image_url: str | None
    url: str
    score: float
    why: Explanation


class SearchResponse(BaseModel):
    query: str
    engine: Engine
    interpreted: Interpretation
    took_ms: float
    results: list[ProductOut]


class Health(BaseModel):
    status: str
    products: int
    engines: list[str]
    index: dict[str, object]


def create_app(services: Mapping[str, SearchService] | None = None, settings: Settings | None = None) -> FastAPI:
    """Build the app. Pass ``services`` in tests; otherwise the index is loaded at startup."""
    settings = settings or Settings.from_env()
    state: dict[str, SearchService] = dict(services or {})
    manifest: dict[str, object] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if not state:
            artifacts = load_artifacts(settings)
            for engine, variant in ENGINE_VARIANTS.items():
                state[engine] = build_service(artifacts, settings, variant)
        paths = IndexPaths(settings.index_dir)
        if paths.manifest.exists():
            manifest.update(json.loads(paths.manifest.read_text(encoding="utf-8")))
        yield

    app = FastAPI(
        title="Semantic Fashion Search",
        version="1.0.0",
        summary="Natural-language product search over the Amazon Fashion catalog.",
        lifespan=lifespan,
    )

    @app.get("/api/search", response_model=SearchResponse)
    def search(
        q: Annotated[str, Query(min_length=1, max_length=300, description="What the shopper typed.")],
        limit: Annotated[int, Query(ge=1, le=50)] = 10,
        engine: Annotated[Engine, Query(description="'keyword' runs the BM25 baseline.")] = "hybrid",
    ) -> SearchResponse:
        service = state.get(engine)
        if service is None:
            raise HTTPException(status_code=503, detail=f"Engine {engine!r} is not loaded.")
        result = service.search(q, limit=limit)
        log.info("search engine=%s took_ms=%.1f hits=%d q=%r", engine, result.took_ms, len(result.hits), q)
        return to_response(result, engine)

    @app.get("/api/health", response_model=Health)
    def health() -> Health:
        any_service = next(iter(state.values()), None)
        return Health(
            status="ok" if any_service else "loading",
            products=len(any_service.products) if any_service else 0,
            engines=sorted(state),
            index=manifest,
        )

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


def to_response(result: SearchResult, engine: Engine) -> SearchResponse:
    parsed = result.query
    audiences = parsed.filters.audiences
    return SearchResponse(
        query=parsed.raw,
        engine=engine,
        interpreted=Interpretation(
            search_text=parsed.text,
            min_price=parsed.filters.min_price,
            max_price=parsed.filters.max_price,
            audiences=sorted(a.value for a in audiences) if audiences is not None else None,
            notes=list(parsed.notes),
        ),
        took_ms=round(result.took_ms, 2),
        results=[_product(hit) for hit in result.hits],
    )


def _product(hit: Hit) -> ProductOut:
    p = hit.product
    return ProductOut(
        id=p.id,
        title=p.title,
        price=p.price,
        rating=p.rating,
        rating_count=p.rating_count,
        store=p.store,
        audience=p.audience.value,
        image_url=p.image_url,
        url=f"https://www.amazon.com/dp/{p.id}",
        score=round(hit.score, 5),
        why=Explanation(
            keyword_rank=hit.ranks.get("keyword"),
            semantic_rank=hit.ranks.get("semantic"),
            matched_terms=list(hit.matched_terms),
        ),
    )
