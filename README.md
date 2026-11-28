<h1 align="center">Semantic Fashion Search</h1>

<p align="center"><strong>Shoppers describe what they need in their own words.<br>This service finds the products that fit.</strong></p>

<p align="center">
  <a href="https://github.com/saman-rahbar/semantic-fashion-search/actions/workflows/ci.yml"><img alt="Checks" src="https://github.com/saman-rahbar/semantic-fashion-search/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11 to 3.13" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-1f5fbf">
  <img alt="Test coverage 97%" src="https://img.shields.io/badge/coverage-97%25-1d7a3e">
  <img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-55534c">
</p>

<p align="center">
  <img src="docs/images/demo.gif" width="880" alt="A shopper types a request in plain English, sees what the service understood, then compares the results with keyword search">
</p>

<p align="center">
  <a href="#results"><b>Results</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#how-it-works"><b>How it works</b></a> ·
  <a href="#design-decisions"><b>Decisions</b></a> ·
  <a href="#models"><b>Models</b></a> ·
  <a href="docs/design.md"><b>Design</b></a>
</p>

## What it does

Keyword search matches words. Ask for *"a rain jacket for a 6-year-old under $40"* and it returns baseball socks labelled for ages 4 to 20. This service reads the request instead:

1. **Reads the rules** in the sentence (a $40 budget, a child) and never shows products that break them.
2. **Searches by words and by meaning**, so *"shades"* finds sunglasses.
3. **Ranks first what both searches agree on**, drops colour repeats of the same item, and says why each result is there.

It runs on an ordinary server with a small open-source embedding model. There is no LLM and no paid API.

## Results

32 test requests, including the three in the brief, against keyword search on the same 49,337 products:

| | Keyword search | This service |
|---|---:|---:|
| A good match in the top 3 | 84% | **100%** |
| Budget and age respected | 63% | **97%** |
| Searches with nothing usable on page one | 6% | **0%** |
| Ranking quality, nDCG@10 (0 to 1) | 0.643 | **0.849** |
| Response time, p95 over HTTP | 1.2 ms | **3.6 ms** (budget 1,500 ms) |

The nDCG gain is +0.21, with a 95% bootstrap range of +0.12 to +0.31. Full report: [docs/evaluation.md](docs/evaluation.md).

## Quick start

Needs Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/). No API keys.

```bash
make install
```

```bash
make build
```

```bash
make serve
```

Then open http://127.0.0.1:8000. `make build` downloads the data (224 MB) and model (83 MB), checks their checksums and builds the index in about 70 seconds. Without uv: `pip install -e ".[dev,tracking,notebooks]"`, then `fashion-search build` and `fashion-search serve`. With Docker: `make docker docker-run`.

## Usage

```bash
uv run fashion-search search "Rain jacket for a 6-year-old under \$40"
```

```
Understood: under $40 · for kids  Searching for: 'Rain jacket for a kids'  (4 ms)

 #   Price       Rating   Product                                                       Why
 1  $26.99      4.5 (2)   WearWide Kid's Rain Jacket: Big Boys Kids Waterproof ...      keyword #3, semantic #1
 2  $19.99      4.6 (3)   Boys Rain jackets Waterproof With Hood Outwear (10, Red)      keyword #7, semantic #5
 3  $39.99  4.5 (1,441)   Mountain Warehouse Torrent Kids Waterproof Rain Jacket ...    keyword #5, semantic #10
```

Over HTTP: `GET /api/search?q=...&limit=10&engine=hybrid` (or `engine=keyword` for the baseline). Interactive docs at http://127.0.0.1:8000/docs.

## How it works

![Architecture: preparation, search, and measurement](docs/diagrams/architecture.png)

| Step | Technique |
|---|---|
| Read budget and audience | Regular expressions, applied as hard filters before ranking |
| Search by words | BM25 over titles and bullet points |
| Search by meaning | all-MiniLM-L6-v2 embeddings of titles, exact cosine |
| Combine | Reciprocal rank fusion, k = 60 |
| Drop repeats | Skip results within cosine 0.92 of one already shown |

More in [docs/design.md](docs/design.md) (components, algorithms, latency, scaling) and [docs/data.md](docs/data.md) (data checks and cleaning). The diagram is also a [PDF](docs/diagrams/architecture.pdf) and [JPEG](docs/diagrams/architecture.jpg).

## Design decisions

**1. Hybrid search with a small local encoder.**
*Instead of* keyword only, embeddings only, or an LLM reranker.
*Because* embeddings plus fusion lift nDCG from 0.756 to 0.871, and MiniLM matched or beat three other encoders at the lowest latency ([Models](#models)).
*Revisit if* a model fine-tuned on shopping queries gains more than 0.03 on a larger held-out set.

**2. Rules for budget and audience, enforced before ranking.**
*Instead of* an LLM parser, or filtering after ranking.
*Because* compliance rises from 63% to 94% at 0.02 ms per query, with the same answer every time; filtering first keeps the page full.
*Revisit if* search logs show common phrasings the rules miss. An LLM parser fits behind the same interface, with the rules as fallback.

**3. Index only priced listings: 49,337 of 826,108.**
*Instead of* the full catalog.
*Because* only 6.1% show a price, budgets can only be checked on those, and they are the active listings (4 times the reviews, 7 times the descriptions).
*Revisit if* the feed gains prices. `--scope all` indexes everything.

**4. Exact search in memory, no vector database.**
*Instead of* FAISS, HNSW or a managed vector store.
*Because* exact cosine over 49k vectors takes 0.7 ms (5 ms at 826k), and filters stay exact.
*Revisit if* the catalog grows past a few million products.

**5. Collapse colour and size variants.**
*Instead of* the raw ranking, or maximal marginal relevance.
*Because* repeats per page fall from 0.69 to 0.03. The 0.92 threshold was measured: 83% of pairs above it are the same item. nDCG dips 0.02 only because the judge counts each colour as a separate hit.
*Revisit if* the catalog gets a product family id.

## Models

Embedding models plug in through [models.toml](models.toml): a Hugging Face repo pinned to a commit and checksum, a download, or a local folder for your own model.

```bash
uv run fashion-search build --model bge-small
```

```bash
make trial MODELS=minilm,bge-small
```

Four encoders, same 32 requests, inside the full pipeline:

| Model | nDCG@10 | vs MiniLM, 95% range | p95 |
|---|---:|---:|---:|
| **all-MiniLM-L6-v2** (default) | **0.849** | | 2.5 ms |
| bge-small-en-v1.5 | 0.836 | −0.013 (−0.032 to +0.005) | 3.6 ms |
| all-mpnet-base-v2 | 0.833 | −0.016 (−0.043 to +0.010) | 5.5 ms |
| multi-qa-MiniLM-L6-cos-v1 | 0.826 | −0.023 (−0.048 to +0.004) | 2.6 ms |

Details in [notebooks/02_retrieval_experiments.ipynb](notebooks/02_retrieval_experiments.ipynb) and [docs/model-trial.html](docs/model-trial.html).

## Tracking and reproducibility

| Command | Output |
|---|---|
| `make evaluate` | [docs/evaluation.md](docs/evaluation.md) |
| `make track` | MLflow runs per pipeline version, and the [stakeholder dashboard](docs/dashboard.html) |
| `make trial MODELS=a,b` | MLflow runs per model, and [docs/model-trial.html](docs/model-trial.html) |
| `make mlflow` | MLflow viewer at http://127.0.0.1:5000 |
| `make notebooks` | Re-runs the [data exploration](notebooks/01_data_exploration.ipynb) and [retrieval experiments](notebooks/02_retrieval_experiments.ipynb) |

Each MLflow run records its settings, metrics grouped as `customer/`, `quality/` and `speed/`, the git commit and the checksums of data, model and test set.

<table>
  <tr>
    <td><img src="docs/images/dashboard.png" alt="Stakeholder dashboard: customer measures by version"></td>
    <td><img src="docs/images/mlflow.png" alt="MLflow chart view: customer measures across pipeline versions"></td>
  </tr>
</table>

## Limitations

- 32 rule-judged test queries. Next step: a larger human-judged set with a held-out split.
- Vocabulary gaps: "job interview" against titles that say "business casual" (nDCG 0.47).
- "Outfit" returns one kind of item, age is not matched to size, and reviews do not affect ranking.

## Project layout

```
src/fashion_search/   the service: parsing, retrieval, ranking, API, CLI, evaluation
models.toml           embedding models you can switch between
eval/                 test requests and pipeline versions
notebooks/            data exploration and retrieval experiments
scripts/              benchmarks, experiments, diagram and demo rendering
tests/                123 tests, offline, about 4 seconds (make check)
docs/                 design, data, evaluation, dashboards, diagrams
```

## Data and licence

Product data: [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), Fashion metadata (McAuley Lab, UC San Diego), downloaded at build time. Default model: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache 2.0; other models per their cards. Code: MIT.
