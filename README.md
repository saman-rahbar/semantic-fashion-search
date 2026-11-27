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
  <a href="#in-plain-words"><b>In plain words</b></a> ·
  <a href="#try-it"><b>Try it</b></a> ·
  <a href="#how-it-works"><b>How it works</b></a> ·
  <a href="#the-evidence"><b>Evidence</b></a> ·
  <a href="#testing-a-new-model"><b>Test a new model</b></a> ·
  <a href="docs/design.md"><b>Design</b></a>
</p>

## In plain words

**The problem.** Most online shops search like a filing clerk: they look for the exact words you typed. Ask for *"a rain jacket for a 6-year-old under $40"* and keyword search notices "6", "year" and "old", then shows baseball socks labelled for ages 4 to 20. It never understood that you set a budget and that the jacket is for a child.

**What this service does instead.** It reads the request the way a good shop assistant would:

1. **It picks out the rules.** A budget of $40, and that the item is for a child. Products that break a rule are never shown.
2. **It searches two ways at once.** By the words in the request, and by what the request means, so *"shades"* finds sunglasses and *"something to keep my neck warm"* finds scarves.
3. **It puts first what both searches agree on.**
4. **It drops repeats.** Amazon lists one jacket in four colours as four products; the page shows it once, so ten results are ten real choices.
5. **It says why.** Each result shows the words it matched and how well it fits the meaning.

**Does it work?** We tested 32 realistic requests, including the three from the brief, against keyword search:

| What a shopper experiences | Keyword search | This service |
|---|---:|---:|
| A good match among the first 3 results | 84% of searches | **100%** |
| Budget and age respected in the results | 63% of results | **97%** |
| Searches where page one has nothing usable | 6% | **0%** |
| Results that fit the request, first page | 63% | **83%** |
| Speed: 95 of 100 searches finish within | 1.2 ms | **3.6 ms** |

The target was 1.5 seconds per search; this is about 400 times faster. It runs on an ordinary server with a small open-source language model, so there is no paid service behind it and no cost per search.

**What it does not do yet.** It does not match a child's age to a clothing size, it treats "outfit" as one kind of item rather than a set (a dress, sandals and a hat), and it does not yet favour products with many good reviews. The [limitations](#limitations-and-next-steps) section lists what would fix each.

## Try it

You need Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/) and about 1.5 GB of disk. Three commands:

```bash
make install
```

```bash
make build
```

```bash
make serve
```

Then open http://127.0.0.1:8000. `make build` downloads the product data (224 MB) and the language model (83 MB), checks both against fixed fingerprints so a changed file is refused, and prepares the search index in about 70 seconds. No API keys are needed.

<details>
<summary>Other ways to run it</summary>

With a copy of the data you already have: `uv run fashion-search build --dataset path/to/meta_Amazon_Fashion.jsonl.gz`

Without uv:

```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev,tracking]"
```

```bash
fashion-search build && fashion-search serve
```

With Docker (the first start downloads the data and builds the index into a volume):

```bash
docker build -t semantic-fashion-search . && docker run --rm -p 8000:8000 -v fashion-data:/data semantic-fashion-search
```

</details>

### From the command line

```bash
uv run fashion-search search "Rain jacket for a 6-year-old under \$40"
```

```
Understood: under $40 · for kids  Searching for: 'Rain jacket for a kids'  (4 ms)

 #   Price       Rating   Product                                                          Why
 1  $26.99      4.5 (2)   WearWide Kid's Rain Jacket: Big Boys Kids Waterproof Full ...    keyword #3, semantic #1
 2  $19.99      4.6 (3)   Boys Rain jackets Waterproof With Hood Outwear (10, Red)         keyword #7, semantic #5
 3  $39.99  4.5 (1,441)   Mountain Warehouse Torrent Kids Waterproof Rain Jacket ...       keyword #5, semantic #10
 4  $23.99     4.6 (22)   LONDON FOG Kids Boy's Fleece Lined Hooded Jacket                 keyword #23, semantic #11
 5  $24.98      1.0 (1)   Kids Toddler Boy Girl Down Jacket Windproof Warm Winter ...      keyword #26, semantic #9
```

Add `--engine keyword` to see what keyword search returns for the same sentence.

### From the API

```bash
curl "http://127.0.0.1:8000/api/search?q=rain+jacket+for+a+6-year-old+under+%2440&limit=1"
```

```json
{
  "query": "rain jacket for a 6-year-old under $40",
  "interpreted": {
    "search_text": "rain jacket for a kids",
    "max_price": 40.0,
    "audiences": ["boys", "girls", "kids"],
    "notes": ["under $40", "for kids"]
  },
  "took_ms": 2.15,
  "results": [
    {
      "title": "WearWide Kid's Rain Jacket: Big Boys Kids Waterproof Full Length Long Hooded Raincoat Jacket for Children - Blue (Medium)",
      "price": 26.99,
      "url": "https://www.amazon.com/dp/B00ZPPVNGU",
      "why": { "keyword_rank": 3, "semantic_rank": 1, "matched_terms": ["rain", "jacket", "kids"] }
    }
  ]
}
```

Interactive API documentation is at http://127.0.0.1:8000/docs.

## How it works

![How a request becomes ten products: preparation, search, and measurement](docs/diagrams/architecture.png)

Also as [PDF](docs/diagrams/architecture.pdf) and [JPEG](docs/diagrams/architecture.jpg).

The work splits in two. **Preparation** happens once: the 826,108 raw listings are cleaned down to 49,337 products that show a price, and two indexes are built, one of words and one of meanings. **Search** happens on every request and touches only those indexes, which is why it takes milliseconds.

| Step | What happens | Technique |
|---|---|---|
| Read the request | Pull out the budget and who it is for; keep the rest as the thing to look for | Regular expressions |
| Apply the rules | Mark every product that breaks the budget or the audience as off limits | A true/false flag per product |
| Search by words | Score products by how well their words match, rarer words counting more | BM25 |
| Search by meaning | Compare the request's meaning with every product title's meaning | Sentence embeddings, all-MiniLM-L6-v2 |
| Combine | Merge the two ranked lists, rewarding products both rank highly | Reciprocal rank fusion |
| Drop repeats | Skip a product that is nearly identical to one already shown | Embedding similarity of 0.92 or more |
| Explain | Attach the matched words and each list's rank | |

[docs/design.md](docs/design.md) covers each step in detail: interfaces, formulas, timings, configuration and how the design grows. [docs/data.md](docs/data.md) shows how the data was checked and cleaned. The terms in the right column are explained in the [glossary](#glossary).

## The evidence

The comparison is fair by construction: the keyword baseline is this same service with the request reader switched off and only word search running. Each row below adds one step.

| Version | Quality score (nDCG@10) | Results that fit | Distinct results that fit | Budget and age respected | Repeats per page | Time, ms (p95) |
|---|---:|---:|---:|---:|---:|---:|
| Keyword search (baseline) | 0.643 | 63% | 61% | 63% | 0.31 | 0.6 |
| + reads budget and audience | 0.756 | 74% | 69% | 94% | 0.56 | 0.7 |
| meaning search only | 0.848 | 83% | 74% | 96% | 1.09 | 2.2 |
| words and meaning combined | 0.871 | 86% | 79% | 97% | 0.69 | 2.5 |
| **+ drops repeats (shipped)** | 0.849 | 83% | **83%** | **97%** | **0.03** | 2.6 |

By kind of request, the quality score goes from 0.349 to 0.645 for the three requests in the brief, 0.736 to 0.841 for occasion requests ("something to wear to a job interview"), 0.406 to 0.831 for requests with a budget or age, and 0.928 to 1.000 for plain keyword requests ("leather belt"). The service is better on 20 of the 32 requests, equal on 9, and slightly worse on 3, by at most 0.07. The gain in quality score is +0.21, with a 95% range of +0.12 to +0.31, so even with only 32 requests it is very unlikely to be luck.

**How "fits" is decided.** Each test request in [eval/queries.toml](eval/queries.toml) has written rules: words the product title must contain, words that rule it out, and the budget and audience to respect. The rules were written before any results were seen. Because they are word rules, they lean in keyword search's favour: they reject a Merrell hiking boot for *"women's waterproof hiking boots under $100"* because its title never says "hiking".

**Why the shipped version scores slightly lower than the row above it.** The rules count four colours of one jacket as four good results. Counting each product once, the shipped version is the best of the five (decision 5 below).

**Speed under load.** On one server process, 95 of 100 searches finish within 3.6 ms with one shopper, 15 ms with 8 at once and 65 ms with 32 at once. The full report is [docs/evaluation.md](docs/evaluation.md), and [docs/experiments.md](docs/experiments.md) shows which settings matter and which do not. Two notebooks show the groundwork: [01_data_exploration](notebooks/01_data_exploration.ipynb) profiles the raw data and every cleaning step, and [02_retrieval_experiments](notebooks/02_retrieval_experiments.ipynb) holds the experiments that set the defaults. Both use only the package's own functions.

## Five design decisions

### 1. Search by words and by meaning, and combine the two

*In short: each method catches what the other misses.*

**Alternatives.** Keyword search alone; meaning search alone; a paid embedding service; a large language model that reranks or writes the answer.

**Evidence.** Meaning search alone lifts the quality score from 0.756 to 0.848 once the rules are read; combining it with word search lifts it to 0.871. Word search is precise on brands and product names; meaning search handles synonyms and descriptions. Reciprocal rank fusion combines them using positions only, so there are no weights to tune, and results barely change across its setting (k from 30 to 120). The language model is small (22 million parameters), runs on the server's own processor in under a millisecond per request, and costs nothing per search. Embedding titles alone beat titles plus bullet points (0.849 against 0.809), because bullet points are mostly care labels and repeated keywords.

**What would change it.** A test set of a few hundred real requests on which a model trained for product search, or a reranker over the top 50, gains more than about 0.03 within the time budget. Today's searches use a quarter of one percent of that budget.

### 2. Read the budget and audience with rules, and enforce them before ranking

*In short: never show a shopper something that breaks what they asked for.*

**Alternatives.** Let meaning search interpret "under $40"; remove rule-breaking products after ranking; ask a large language model to read the request.

**Evidence.** Reading the rules alone takes "budget and age respected" from 63% to 94% and the quality score from 0.643 to 0.756. Neither keyword nor meaning search can compare numbers. Applying the rules before ranking gives a full page of valid products whenever ten exist; removing products afterwards can leave three. The rules take 0.02 ms, always give the same answer and have 27 tests. A large language model would add hundreds of milliseconds, a cost per search and another way to fail, with no gain on the request types in the brief. Audience is read on two axes: a life stage narrows ("6-year-old" means children's items only), a gender only excludes ("my son" removes women's and girls' items but keeps men's, since a son can be 30).

**What would change it.** Search logs showing many budget or audience phrasings the rules miss. A language-model reader can replace the rules without changing anything else; I would give it a 400 ms time limit and fall back to the rules.

### 3. Search only the products that show a price: 49,337 of 826,108

*In short: a budget can only be respected on a product with a price, and those are the active listings.*

**Alternatives.** Search every listing; keep the most reviewed.

**Evidence.** Only 6.1% of listings show a price. Those listings average four times as many reviews (59.5 against 15.3), are seven times as likely to have a description (35% against 5%), and were mostly listed in 2019 to 2022, where unpriced ones cluster in 2016 to 2019. Fewer products also keep preparation to about 70 seconds.

**What would change it.** A catalog feed with current prices for the rest. `fashion-search build --scope all` includes every listing with no code change; searching all 826,108 takes about 5 ms, though it needs 1.3 GB of memory.

### 4. Compare against every product directly instead of using a vector database

*In short: at this size, the simple way is faster, exact and has nothing extra to run.*

**Alternatives.** An approximate index such as FAISS or HNSW; a vector database such as Qdrant, pgvector or OpenSearch.

**Evidence.** Comparing a request with all 49,337 products takes 0.7 ms. The rules stay exact: approximate indexes miss results when a rule removes most products, which is the "kids, under $40" case. There is one process and nothing else to deploy or keep in sync.

**What would change it.** A catalog of several million products, or many servers sharing one index. The replacement plugs in behind the same interface as today's search.

### 5. Drop colour and size repeats, even though the quality score falls slightly

*In short: four colours of one jacket are one choice, not four.*

**Alternatives.** Show the ranking as it is; a standard diversity method (maximal marginal relevance); group by a product family code.

**Evidence.** Repeats fall from 0.69 to 0.03 per page, and distinct good results rise from 79% to 83%. The quality score drops from 0.871 to 0.849 only because the rules reward repeats. The 0.92 cut-off was measured, not tuned: among top results, 83% of pairs this similar were the same item in another colour or size, and below it 6% or fewer were. The diversity method was tried first; it cost quality and still showed the four colours, because combined scores are nearly flat at the top.

**What would change it.** A product family code in the catalog (group by it instead), or click data showing shoppers want each colour as its own result.

## Testing a new model

Models plug in without code changes, so trying a newer public model or one of your own is a short, measured routine:

1. **Register it** in [models.toml](models.toml): either a download pinned by checksum, or a local folder holding your own model exported to ONNX.
2. **Index the catalog with it.** `uv run fashion-search build --model bge-small` adds its vectors next to the current model's; nothing is replaced.
3. **Compare.** `make trial MODELS=minilm,bge-small` runs the shipped pipeline once per model on the same test searches, beside keyword search. Each model becomes an MLflow run with a written summary, and the results also appear on a stakeholder page at `docs/model-trial.html`.
4. **Switch if it wins.** `FASHION_SEARCH_MODEL=bge-small make serve`. To keep the history, add it as a version in [eval/versions.toml](eval/versions.toml).

A model that is not an ONNX export, such as a PyTorch checkpoint or a hosted service, needs one small class with two methods (`encode_documents` and `encode_query`) registered under a new kind in `embeddings.py`. A reranker or any other step after ranking plugs in the same way, as a `ResultStage` in `ranking.py`.

## Reproducibility, MLflow and the stakeholder dashboard

Every number in this README can be regenerated with one command:

| Command | What it produces |
|---|---|
| `make evaluate` | the full comparison, [docs/evaluation.md](docs/evaluation.md) |
| `make experiments` | the settings checks, [docs/experiments.md](docs/experiments.md) |
| `make track` | one MLflow record per version, and the [stakeholder dashboard](docs/dashboard.html) |
| `make trial MODELS=a,b` | a model trial: one MLflow record per model, and `docs/model-trial.html` |
| `make mlflow` | the MLflow viewer at http://127.0.0.1:5000 |
| `make benchmark` | speed with 1, 8 and 32 shoppers at once (server running) |

[eval/versions.toml](eval/versions.toml) lists six versions of the pipeline, from keyword search to what ships, each adding one change and pinning its own settings. `make track` rebuilds each from that file and records it in MLflow with its settings, results, per-request detail, the git commit and the fingerprints of the data, model and test set. Anyone can reproduce any version without an old copy of the code.

In the MLflow viewer, metrics are grouped so the charts read on their own: `customer/` for what a shopper notices (good match in the top 3, budget respected), `quality/` for ranking metrics and `speed/` for latency. Every run carries a short written comparison with the reference run, shown as its description, and the stakeholder dashboard is attached to each set of runs.

![MLflow chart view: each customer measure compared across the six pipeline versions](docs/images/mlflow.png)

The same records feed a dashboard for non-technical readers. It answers questions such as *"how often does a shopper see a good match before scrolling?"* and *"do we respect the budget?"*, shows how each version moved those answers, and maps each one back to the engineering metric it comes from.

![Stakeholder dashboard: customer measures by version](docs/images/dashboard.png)

## Limitations and next steps

- **The test set is small.** 32 requests, judged by written rules. The title-only choice was made on the same requests. Next: a few hundred requests from real search logs, judged by people, split into a set for tuning and a set for the final check.
- **Some shopper words never appear in product titles.** For *"something to wear to a job interview"*, sellers write "business casual" or "office", so the quality score is 0.47 and several listings that merely mention "job", such as a socks pack called "The Job Site", get through. For *"men's running shoes under $50"*, the small model mixes up running shoes and running shorts. A model trained on shopping queries, or rewriting the request into catalog vocabulary, is the first thing to test.
- **"Outfit" means one kind of item.** The beach request returns dresses, cover-ups and rompers, rarely sandals or a hat. Splitting an outfit into item types and filling each is the natural next feature.
- **Age is not matched to size.** "6-year-old" limits results to children's items but does not prefer size 6.
- **No review signal.** Reviews play no part in ranking yet: for the rain jacket request, a jacket with 2 reviews ranks above one with 1,441. A small boost for well-reviewed products, checked against click data, would help.

## For engineers

```
src/fashion_search/
  config.py             settings with defaults; each one overridable by a FASHION_SEARCH_* variable
  domain.py             Product, Filters, ParsedQuery, Hit, SearchResult
  catalog.py            clean the raw data, work out the audience, store products
  text.py               word splitting and stemming, shared by word search and explanations
  query_parser.py       budget and audience
  model_registry.py     which embedding models exist, read from models.toml
  embeddings.py         run a model: ONNX Runtime by default, other kinds plug in
  retrievers.py         word search (BM25) and meaning search (cosine similarity)
  filters.py            the shopper's rules as a yes or no per product
  ranking.py            combine the two lists; steps after ranking, such as dropping repeats
  service.py            the search pipeline
  container.py          the one place that decides which parts work together
  indexer.py            preparation, one set of vectors per model, with a manifest
  api.py, cli.py        HTTP and command line
  web/                  the demo page
  evaluation/
    judgments.py        test rules: what counts as a good result
    metrics.py          precision, nDCG, repeats, confidence intervals
    runner.py           score every pipeline variant (report.py writes the Markdown)
    kpis.py             customer measures, each tied to its engineering metric
    versions.py         what to compare: pipeline versions or a model trial
    mlflow_tracking.py  record runs in MLflow
    dashboard.py        the stakeholder page
models.toml             embedding models you can switch between
eval/                   test requests and pipeline versions
notebooks/              data exploration and the retrieval experiments, with outputs saved
scripts/                experiments, speed test, diagram rendering, demo recording
tests/                  119 tests, no network needed, about 4 seconds
docs/                   design, data checks, evaluation, experiments, dashboards, diagrams
```

`make check` runs the linter, strict type checking and the tests (97% line coverage). The same checks run on GitHub Actions for every push. The tests need no data, model or network: a tiny stand-in replaces the language model. [docs/diagrams/components.pdf](docs/diagrams/components.pdf) shows how the parts connect and how the design follows the SOLID principles; [docs/design.md](docs/design.md) covers adding a model, a retriever or a ranking step.

## Glossary

| Term | Plain meaning |
|---|---|
| Keyword search, BM25 | Matches the words you typed. BM25 is the standard formula: rare words count more, and a word repeated in a long title counts less. |
| Embedding | A list of 384 numbers that captures what a sentence means. Sentences with similar meaning get similar numbers, even with no words in common. |
| Language model | Here, a small open-source model (all-MiniLM-L6-v2) that turns text into embeddings. It runs on the server and does not generate text. |
| Reciprocal rank fusion | A way to merge two ranked lists: each product earns points for its position in each list, so products both lists like rise to the top. |
| Quality score, nDCG@10 | From 0 to 1, how good the first ten results are, giving more credit to good results near the top. 1 means every slot that could hold a good result does. |
| Precision@10 | Share of the first ten results that fit the request. |
| p95 | 95 of every 100 searches are at least this fast. |
| 95% range (bootstrap interval) | How much the measured gain could move if we had picked a different 32 requests. |
| MLflow | An open-source tool that keeps a record of every version tested: its settings, results and inputs. |

## Data and licence

Product data: [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), Fashion metadata, McAuley Lab, UC San Diego (Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024). It is downloaded during preparation and not stored in this repository. Language model: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache 2.0. Code: MIT.
