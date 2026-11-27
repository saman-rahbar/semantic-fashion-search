"""The offline build and the online service, joined: raw dump to index to search to HTTP."""

import gzip
import json

import pytest
from fastapi.testclient import TestClient

from fashion_search.api import create_app
from fashion_search.config import Settings
from fashion_search.container import VARIANTS, IndexNotBuiltError, build_service, load_artifacts
from fashion_search.downloads import ChecksumError, fetch, sha256_of
from fashion_search.indexer import IndexPaths, build_index


def quiet(_: str) -> None:
    pass


@pytest.fixture
def settings(tmp_path):
    return Settings(home=tmp_path / "data")


@pytest.fixture
def built(raw_dump, settings, encoder):
    return build_index(raw_dump, encoder, settings.index_dir, model="minilm", log=quiet)


def test_build_writes_manifest_with_provenance(built, raw_dump, settings):
    assert built["products"] == 2
    assert built["dataset"]["sha256"] == sha256_of(raw_dump)
    assert set(built["models"]) == {"minilm"}
    assert json.loads((settings.index_dir / "manifest.json").read_text()) == built


def test_every_variant_runs_on_a_built_index(built, settings, encoder):
    artifacts = load_artifacts(settings, encoder)
    for variant in VARIANTS:
        result = build_service(artifacts, settings, variant).search("kids rain jacket", limit=2)
        assert result.hits[0].product.title == "Kids Rain Jacket"


def test_a_second_model_is_added_beside_the_first(built, raw_dump, settings, encoder):
    build_index(raw_dump, encoder, settings.index_dir, model="candidate", log=quiet)
    paths = IndexPaths(settings.index_dir)
    assert paths.has_model("minilm") and paths.has_model("candidate")
    candidate = load_artifacts(Settings(home=settings.home, model="candidate"), encoder)
    assert candidate.model == "candidate"


def test_a_changed_catalog_drops_vectors_of_other_models(built, settings, encoder, tmp_path):
    smaller = tmp_path / "smaller.jsonl.gz"
    with gzip.open(smaller, "wt") as handle:
        handle.write(json.dumps({"parent_asin": "Z", "title": "Wool Scarf", "price": 9.0}) + "\n")
    build_index(smaller, encoder, settings.index_dir, model="candidate", log=quiet)
    paths = IndexPaths(settings.index_dir)
    assert paths.has_model("candidate")
    assert not paths.has_model("minilm")
    assert not paths.vectors("minilm").exists()


def test_unknown_variant_is_rejected(built, settings, encoder):
    with pytest.raises(ValueError, match="Unknown variant"):
        build_service(load_artifacts(settings, encoder), settings, "magic")


def test_missing_index_names_the_command_to_run(settings):
    with pytest.raises(IndexNotBuiltError, match="fashion-search build --model minilm"):
        load_artifacts(settings)


def test_bad_scope_is_rejected(raw_dump, settings, encoder):
    with pytest.raises(ValueError):
        build_index(raw_dump, encoder, settings.index_dir, model="minilm", scope="some", log=quiet)


def test_app_loads_index_at_startup(built, settings, encoder, monkeypatch):
    monkeypatch.setattr("fashion_search.container.load_encoder", lambda spec, home: encoder)
    with TestClient(create_app(settings=settings)) as client:
        health = client.get("/api/health").json()
        assert health["products"] == 2
        assert health["index"]["products"] == 2
        body = client.get("/api/search", params={"q": "sun hat for the beach"}).json()
        assert body["results"][0]["title"] == "Beach Sun Hat"


def test_fetch_verifies_checksums(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"catalog")
    good = sha256_of(source)
    target = tmp_path / "copy" / "file.bin"
    assert fetch(source.as_uri(), target, good) == target
    assert target.read_bytes() == b"catalog"
    with pytest.raises(ChecksumError):
        fetch(source.as_uri(), tmp_path / "other.bin", "0" * 64)
    assert not (tmp_path / "other.bin").exists()


def test_settings_read_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("FASHION_SEARCH_RRF_K", "30")
    monkeypatch.setenv("FASHION_SEARCH_HOME", str(tmp_path))
    monkeypatch.setenv("FASHION_SEARCH_MODEL", "bge-small")
    settings = Settings.from_env(candidates=50)
    assert (settings.rrf_k, settings.candidates, settings.model) == (30, 50, "bge-small")
    assert settings.index_dir == tmp_path / "index"
