"""Adding, describing and validating embedding models."""

from pathlib import Path

import pytest

from fashion_search.embeddings import load_encoder
from fashion_search.model_registry import DEFAULT_MODEL, ModelSpec, UnknownModelError, get_model, load_registry

ROOT = Path(__file__).resolve().parents[1]


def test_default_model_is_built_in_and_pinned():
    spec = get_model(DEFAULT_MODEL)
    assert spec.url and spec.sha256 and spec.pooling == "mean"
    assert spec.directory(Path("data")) == Path("data/models/minilm")


def test_models_file_adds_and_overrides_entries(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text(
        '[model.bge-small]\npath = "models/bge"\npooling = "cls"\nquery_prefix = "Represent: "\n'
        '[model.minilm]\npath = "models/my-minilm"\n'
    )
    models = load_registry(path)
    assert models["bge-small"].query_prefix == "Represent: "
    assert models["bge-small"].directory(Path("data")) == Path("models/bge")
    assert models["minilm"].path == "models/my-minilm"


def test_missing_models_file_leaves_the_built_in_model(tmp_path):
    assert list(load_registry(tmp_path / "absent.toml")) == [DEFAULT_MODEL]


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"url": "https://x/model.tar.gz", "path": "models/x"},
        {"url": "https://x/model.tar.gz"},
        {"path": "models/x", "pooling": "max"},
    ],
)
def test_invalid_specs_are_refused(fields):
    with pytest.raises(ValueError):
        ModelSpec(name="x", **fields)


def test_unknown_model_lists_the_known_ones():
    with pytest.raises(UnknownModelError, match="minilm"):
        get_model("nope")


def test_unknown_encoder_kind_is_refused():
    with pytest.raises(ValueError, match="known kinds"):
        load_encoder(ModelSpec(name="x", path="models/x", kind="pytorch"), Path("data"))


def test_shipped_models_file_parses():
    assert DEFAULT_MODEL in load_registry(ROOT / "models.toml")
