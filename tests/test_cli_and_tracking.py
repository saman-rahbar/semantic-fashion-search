"""Command line, evaluation report and MLflow tracking, run against a tiny built index."""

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

runner = CliRunner()


@pytest.fixture
def workspace(tmp_path, raw_dump, monkeypatch):
    """A built index in a temporary data directory, with the ONNX model swapped for the test encoder."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FASHION_SEARCH_HOME", str(tmp_path / "data"))
    monkeypatch.setattr("fashion_search.cli.OnnxEncoder", lambda _: HashingEncoder())
    monkeypatch.setattr("fashion_search.container.OnnxEncoder", lambda _: HashingEncoder())
    monkeypatch.setattr("fashion_search.cli.fetch_model", lambda *a, **k: None)
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "queries.toml").write_text(QUERIES)
    (tmp_path / "eval" / "versions.toml").write_text(VERSIONS)
    result = runner.invoke(app, ["build", "--dataset", str(raw_dump)])
    assert result.exit_code == 0, result.output
    return tmp_path


def test_build_reports_product_count(workspace):
    manifest = json.loads((workspace / "data" / "index" / "manifest.json").read_text())
    assert manifest["products"] == 2
    assert manifest["model"]["embedded_text"] == "title"


def test_search_prints_interpretation_and_results(workspace):
    result = runner.invoke(app, ["search", "kids rain jacket under $30", "-n", "2"])
    assert result.exit_code == 0, result.output
    assert "under $30" in result.output
    assert "Kids Rain Jacket" in result.output


def test_search_json_output_and_empty_results(workspace):
    result = runner.invoke(app, ["search", "rain jacket for a toddler under $5", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["results"] == []


def test_evaluate_writes_report_and_json(workspace):
    result = runner.invoke(app, ["evaluate", "--repeats", "2", "--report", "out/evaluation.md"])
    assert result.exit_code == 0, result.output
    report = (workspace / "out" / "evaluation.md").read_text()
    assert "| `keyword` |" in report and "| `hybrid+dedup` |" in report
    data = json.loads((workspace / "out" / "evaluation.json").read_text())
    assert data["summary"]["queries"] == 2


def test_track_writes_dashboard_without_mlflow(workspace):
    result = runner.invoke(app, ["track", "--no-mlflow", "--repeats", "1", "--dashboard", "out/dashboard.html"])
    assert result.exit_code == 0, result.output
    html = (workspace / "out" / "dashboard.html").read_text()
    assert "/*__DASHBOARD_DATA__*/null" not in html
    data = json.loads((workspace / "out" / "dashboard.json").read_text())
    assert [v["version"] for v in data["versions"]] == ["0.1", "0.9", "1.0"]
    assert data["provenance"]["mlflow_parent_run"] == "not logged"
    assert (workspace / "data" / "index" / "vectors.title+bullets.npy").exists()


def test_track_logs_a_run_per_version_to_mlflow(workspace):
    mlflow = pytest.importorskip("mlflow")
    result = runner.invoke(app, ["track", "--repeats", "1", "--dashboard", "out/dashboard.html"])
    assert result.exit_code == 0, result.output
    data = json.loads((workspace / "out" / "dashboard.json").read_text())
    run_ids = [v["run_id"] for v in data["versions"]]
    assert all(run_ids)

    mlflow.set_tracking_uri(f"sqlite:///{workspace / 'data' / 'mlflow' / 'mlflow.db'}")
    run = mlflow.get_run(run_ids[-1])
    assert run.data.params["variant"] == "hybrid+dedup"
    assert run.data.params["duplicate_threshold"] == "0.92"
    assert mlflow.get_run(run_ids[1]).data.params["duplicate_threshold"] == "0.97"
    assert run.data.tags["dataset_sha256"] == data["provenance"]["dataset_sha256"]
    assert "kpi_good_match_top3" in run.data.metrics


def test_unknown_variant_in_versions_file_is_rejected(tmp_path):
    from fashion_search.evaluation.tracking import load_versions

    path = tmp_path / "versions.toml"
    path.write_text('[[version]]\nversion = "1"\ntitle = "x"\nchange = "x"\nvariant = "magic"\n')
    with pytest.raises(ValueError, match="unknown variant"):
        load_versions(path)


MODEL_DIR = Settings.from_env().model_dir


@pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="ONNX model not downloaded")
def test_onnx_encoder_produces_unit_vectors_that_rank_sensibly():
    from fashion_search.embeddings import OnnxEncoder

    encoder = OnnxEncoder(Path(MODEL_DIR).resolve())
    docs = encoder.encode(["Kids Waterproof Rain Jacket", "Men's Leather Belt", "Women's Bikini Set"])
    query = encoder.encode(["raincoat for a child"])[0]
    assert docs.shape == (3, 384)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)
    assert int(np.argmax(docs @ query)) == 0
    assert encoder.encode([]).shape[0] == 0
