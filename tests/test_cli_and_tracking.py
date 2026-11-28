"""Command line, evaluation report, MLflow tracking and model trials, against a tiny built index."""

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from conftest import HashingEncoder
from fashion_search.cli import app
from fashion_search.config import Settings

QUERIES = """
[[query]]
id = "rain"
category = "brief"
text = "rain jacket for a kid under $30"
all_of = [['rain'], ['jacket']]
audience = "kids"
max_price = 30

[[query]]
id = "hat"
category = "keyword"
text = "sun hat"
all_of = [['hat']]
"""

VERSIONS = """
[[version]]
version = "0.1"
title = "Keyword search"
change = "Baseline."
variant = "keyword"

[[version]]
version = "0.9"
title = "Hybrid on longer text"
change = "Embeds title and bullets."
variant = "hybrid+dedup"
embedded_text = "title+bullets"
settings = { duplicate_threshold = 0.97 }

[[version]]
version = "1.0"
title = "Shipping version"
change = "Titles only, duplicates collapsed."
variant = "hybrid+dedup"
"""

MODELS = """
[model.local]
description = "A model exported to a local folder"
path = "data/models/local"
pooling = "cls"
"""

runner = CliRunner()


def invoke(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


@pytest.fixture
def workspace(tmp_path, raw_dump, monkeypatch):
    """A built index in a temporary folder, with the ONNX model swapped for the test encoder."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FASHION_SEARCH_HOME", str(tmp_path / "data"))
    for module in ("fashion_search.cli", "fashion_search.container"):
        monkeypatch.setattr(f"{module}.load_encoder", lambda spec, home: HashingEncoder())
    monkeypatch.setattr("fashion_search.downloads.fetch_model", lambda url, folder, *a, **k: folder)
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "queries.toml").write_text(QUERIES)
    (tmp_path / "eval" / "versions.toml").write_text(VERSIONS)
    (tmp_path / "models.toml").write_text(MODELS)
    invoke("build", "--dataset", str(raw_dump))
    return tmp_path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def test_build_reports_product_count(workspace):
    manifest = read_json(workspace / "data" / "index" / "manifest.json")
    assert manifest["products"] == 2
    assert manifest["models"]["minilm"]["embedded_text"] == "title"


def test_search_prints_interpretation_and_results(workspace):
    output = invoke("search", "kids rain jacket under $30", "-n", "2")
    assert "under $30" in output
    assert "Kids Rain Jacket" in output


def test_search_json_output_and_empty_results(workspace):
    output = invoke("search", "rain jacket for a toddler under $5", "--json")
    assert json.loads(output)["results"] == []


def test_evaluate_writes_report_and_json(workspace):
    invoke("evaluate", "--repeats", "2", "--report", "out/evaluation.md")
    report = (workspace / "out" / "evaluation.md").read_text()
    assert "| `keyword` |" in report and "| `hybrid+dedup` |" in report
    assert read_json(workspace / "out" / "evaluation.json")["summary"]["queries"] == 2


def test_track_writes_dashboard_without_mlflow(workspace):
    invoke("track", "--no-mlflow", "--repeats", "1", "--dashboard", "out/dashboard.html")
    assert "/*__DASHBOARD_DATA__*/null" not in (workspace / "out" / "dashboard.html").read_text()
    data = read_json(workspace / "out" / "dashboard.json")
    assert [v["label"] for v in data["versions"]] == ["v0.1", "v0.9", "v1.0"]
    assert data["heading"] == "Search quality, version by version"
    assert data["provenance"]["mlflow_parent_run"] == "not logged"
    assert (workspace / "data" / "index" / "vectors" / "minilm.title+bullets.npy").exists()


def test_track_logs_readable_runs_to_mlflow(workspace):
    mlflow = pytest.importorskip("mlflow")
    invoke("track", "--repeats", "1", "--dashboard", "out/dashboard.html")
    data = read_json(workspace / "out" / "dashboard.json")
    run_ids = [v["run_id"] for v in data["versions"]]
    assert all(run_ids)

    mlflow.set_tracking_uri(f"sqlite:///{workspace / 'data' / 'mlflow' / 'mlflow.db'}")
    latest = mlflow.get_run(run_ids[-1])
    assert latest.data.params["variant"] == "hybrid+dedup"
    assert latest.data.params["duplicate_threshold"] == "0.92"
    assert mlflow.get_run(run_ids[1]).data.params["duplicate_threshold"] == "0.97"
    assert latest.data.tags["dataset_sha256"] == data["provenance"]["dataset_sha256"]
    assert {"customer/good_match_top3_pct", "quality/ndcg_at_10", "speed/p95_ms"} <= set(latest.data.metrics)
    assert "Good match in the top 3" in latest.data.tags["mlflow.note.content"]

    parent = mlflow.get_run(data["provenance"]["mlflow_parent_run"])
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(parent.info.run_id)}
    assert "dashboard.html" in artifacts


def test_a_model_trial_compares_models_against_the_baseline(workspace):
    folder = workspace / "data" / "models" / "local"
    folder.mkdir(parents=True)
    (folder / "model.onnx").touch()
    (folder / "tokenizer.json").touch()
    invoke("build", "--model", "local", "--dataset", str(workspace / "meta.jsonl.gz"))
    invoke("track", "--models", "minilm,local", "--no-mlflow", "--repeats", "1")
    data = read_json(workspace / "docs" / "model-trial.json")
    assert data["heading"] == "Model trial: minilm, local"
    assert [(v["label"], v["model"], v["variant"]) for v in data["versions"]] == [
        ("baseline", "minilm", "keyword"),
        ("minilm", "minilm", "hybrid+dedup"),
        ("local", "local", "hybrid+dedup"),
    ]


def test_a_local_model_without_files_is_refused(workspace):
    result = runner.invoke(app, ["build", "--model", "local", "--dataset", str(workspace / "meta.jsonl.gz")])
    assert result.exit_code != 0
    assert "model.onnx" in result.output


MODEL_DIR = Settings().model_spec.directory(Settings().home)


@pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="ONNX model not downloaded")
def test_onnx_encoder_produces_unit_vectors_that_rank_sensibly():
    from fashion_search.embeddings import OnnxEncoder

    folder = MODEL_DIR.resolve()
    encoder = OnnxEncoder(folder)
    docs = encoder.encode_documents(["Kids Waterproof Rain Jacket", "Men's Leather Belt", "Women's Bikini Set"])
    query = encoder.encode_query("raincoat for a child")
    assert docs.shape == (3, 384)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)
    assert int(np.argmax(docs @ query)) == 0
    assert encoder.encode_documents([]).shape[0] == 0

    cls_pooled = OnnxEncoder(folder, pooling="cls", query_prefix="query: ").encode_query("raincoat")
    assert np.isclose(np.linalg.norm(cls_pooled), 1.0, atol=1e-5)
    assert not np.allclose(cls_pooled, encoder.encode_query("raincoat"))
