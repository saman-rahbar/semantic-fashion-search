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


def test_hugging_face_models_must_be_pinned():
    spec = ModelSpec(name="x", huggingface="org/model", revision="abc123", sha256="f" * 64)
    assert spec.directory(Path("data")) == Path("data/models/x")
    with pytest.raises(ValueError, match="revision"):
        ModelSpec(name="x", huggingface="org/model", sha256="f" * 64)
    with pytest.raises(ValueError, match="exactly one"):
        ModelSpec(name="x", huggingface="org/model", revision="abc", path="models/x", sha256="f" * 64)


def test_shipped_models_are_pinned_hugging_face_models():
    models = load_registry(ROOT / "models.toml")
    assert {"minilm", "multi-qa-minilm", "mpnet", "bge-small"} <= set(models)
    for name in ("multi-qa-minilm", "mpnet", "bge-small"):
        assert models[name].huggingface and models[name].revision and len(models[name].sha256 or "") == 64


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """A folder laid out like Hugging Face's download URLs, served through HF_ENDPOINT."""
    files = tmp_path / "hub" / "org" / "model" / "resolve" / "abc123"
    (files / "onnx").mkdir(parents=True)
    (files / "onnx" / "model.onnx").write_bytes(b"onnx weights")
    (files / "tokenizer.json").write_text("{}")
    monkeypatch.setenv("HF_ENDPOINT", (tmp_path / "hub").as_uri())
    return files


def test_hugging_face_model_is_downloaded_and_checked(fake_hub, tmp_path):
    from fashion_search.downloads import ChecksumError, ensure_model, sha256_of

    good = sha256_of(fake_hub / "onnx" / "model.onnx")
    spec = ModelSpec(name="remote", huggingface="org/model", revision="abc123", sha256=good)
    folder = ensure_model(spec, tmp_path / "data")
    assert (folder / "model.onnx").read_bytes() == b"onnx weights"
    assert (folder / "tokenizer.json").exists()

    tampered = ModelSpec(name="tampered", huggingface="org/model", revision="abc123", sha256="0" * 64)
    with pytest.raises(ChecksumError):
        ensure_model(tampered, tmp_path / "data")


def test_local_model_with_missing_files_is_refused(tmp_path):
    from fashion_search.downloads import ensure_model

    spec = ModelSpec(name="mine", path=str(tmp_path / "mine"))
    with pytest.raises(FileNotFoundError, match=r"model\.onnx and tokenizer\.json"):
        ensure_model(spec, tmp_path)
