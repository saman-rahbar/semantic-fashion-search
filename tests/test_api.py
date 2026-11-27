import pytest
from fastapi.testclient import TestClient

from fashion_search.api import create_app
from fashion_search.config import Settings
from fashion_search.query_parser import PassthroughParser
from fashion_search.service import SearchService


@pytest.fixture
def client(service, products, keyword, tmp_path):
    baseline = SearchService(products, PassthroughParser(), [keyword])
    app = create_app({"hybrid": service, "keyword": baseline}, Settings(home=tmp_path))
    with TestClient(app) as test_client:
        yield test_client


def test_search_returns_results_with_interpretation(client):
    response = client.get("/api/search", params={"q": "rain jacket for a 6-year-old under $40", "limit": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["engine"] == "hybrid"
    assert body["interpreted"]["max_price"] == 40
    assert body["interpreted"]["audiences"] == ["boys", "girls", "kids"]
    assert body["interpreted"]["notes"] == ["under $40", "for kids"]
    assert 1 <= len(body["results"]) <= 3
    first = body["results"][0]
    assert first["price"] <= 40
    assert first["url"].startswith("https://www.amazon.com/dp/")
    assert set(first["why"]) == {"keyword_rank", "semantic_rank", "matched_terms"}


def test_keyword_engine_is_the_unparsed_baseline(client):
    body = client.get("/api/search", params={"q": "rain jacket under $40", "engine": "keyword"}).json()
    assert body["engine"] == "keyword"
    assert body["interpreted"]["max_price"] is None
    assert all(r["why"]["semantic_rank"] is None for r in body["results"])


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"q": ""},
        {"q": "x" * 301},
        {"q": "dress", "limit": 0},
        {"q": "dress", "limit": 51},
        {"q": "dress", "engine": "llm"},
    ],
)
def test_invalid_requests_are_rejected(client, params):
    assert client.get("/api/search", params=params).status_code == 422


def test_health_reports_catalog_size(client, products):
    body = client.get("/api/health").json()
    assert body == {"status": "ok", "products": len(products), "engines": ["hybrid", "keyword"], "index": {}}


def test_demo_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "<html" in response.text.lower()


def test_openapi_schema_documents_the_search_endpoint(client):
    assert "/api/search" in client.get("/openapi.json").json()["paths"]
