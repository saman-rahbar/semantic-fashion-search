# Semantic Fashion Search

Type what you need in plain English, such as *"rain jacket for a 6-year-old under $40"*, and get products that fit. The service reads the budget and who the item is for, enforces both, and ranks 49,337 Amazon Fashion products by meaning as well as by keywords. Every result says why it was chosen.

![Demo: a shopper searches in plain English and compares the result with keyword search](docs/images/demo.gif)

| What a shopper sees | Keyword search today | This service |
|---|---:|---:|
| A good match in the top 3 results | 84% | **100%** |
| Budget and age requests respected | 63% | **97%** |
| Searches with nothing usable on page one | 6% | **0%** |
| The same item repeated on page one | 0.31 per page | **0.03** |
| Response time, 95th percentile over HTTP | 1.2 ms | **3.6 ms** |

Measured on 32 test searches, including the three in the brief, with relevance rules written before any results were seen. The ranking metric nDCG@10 goes from 0.643 to 0.849 (95% bootstrap interval for the gain: +0.12 to +0.31). Full report in [docs/evaluation.md](docs/evaluation.md).

## Quick start

Needs Python 3.11 to 3.13 and about 1.5 GB of disk. With [uv](https://docs.astral.sh/uv/):

```bash
make install
```

```bash
make build
```

```bash
make serve
```

Then open http://127.0.0.1:8000. `make build` downloads the dataset (224 MB) and the embedding model (83 MB), checks both against pinned SHA-256 checksums and builds the index in about 70 seconds. If you already have `meta_Amazon_Fashion.jsonl.gz`, pass it in and skip the download: `uv run fashion-search build --dataset path/to/file`.

<details>
<summary>Without uv, or with Docker</summary>

```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev,tracking]"
```

```bash
fashion-search build && fashion-search serve
```

Docker builds the index into a volume on first start:

```bash
docker build -t semantic-fashion-search . && docker run --rm -p 8000:8000 -v fashion-data:/data semantic-fashion-search
```

</details>

No API keys are needed. Nothing calls a hosted model: the embedding model runs in-process on CPU.

## Sample usage

From the command line:

```bash
uv run fashion-search search "Rain jacket for a 6-year-old under \$40"
```

```
Rain jacket for a 6-year-old under $40
Understood: under $40 · for kids  Searching for: 'Rain jacket for a kids'  (4 ms)

 #   Price       Rating   Product                                                          Why
 1  $26.99      4.5 (2)   WearWide Kid's Rain Jacket: Big Boys Kids Waterproof Full ...    keyword #3, semantic #1
 2  $19.99      4.6 (3)   Boys Rain jackets Waterproof With Hood Outwear (10, Red)         keyword #7, semantic #5
 3  $39.99  4.5 (1,441)   Mountain Warehouse Torrent Kids Waterproof Rain Jacket ...       keyword #5, semantic #10
 4  $23.99     4.6 (22)   LONDON FOG Kids Boy's Fleece Lined Hooded Jacket                 keyword #23, semantic #11
 5  $24.98      1.0 (1)   Kids Toddler Boy Girl Down Jacket Windproof Warm Winter ...      keyword #26, semantic #9
```

The keyword baseline on the same sentence returns baseball socks, a princess toy set and a harmonica keychain. Titles padded with ages, such as *"Baseball Socks 3 Pairs for Kid Youth Adult(4-20 Years Old)"*, match "6", "year" and "old" more strongly than most rain jackets match "rain jacket". Try it with `--engine keyword`.

From the HTTP API (interactive docs at http://127.0.0.1:8000/docs):

```bash
curl "http://127.0.0.1:8000/api/search?q=rain+jacket+for+a+6-year-old+under+%2440&limit=1"
```

```json
{
  "query": "rain jacket for a 6-year-old under $40",
  "engine": "hybrid",
  "interpreted": {
    "search_text": "rain jacket for a kids",
    "max_price": 40.0,
    "audiences": ["boys", "girls", "kids"],
    "notes": ["under $40", "for kids"]
  },
  "took_ms": 2.15,
  "results": [
    {
      "id": "B00ZPPVNGU",
      "title": "WearWide Kid's Rain Jacket: Big Boys Kids Waterproof Full Length Long Hooded Raincoat Jacket for Children - Blue (Medium)",
      "price": 26.99,
      "rating": 4.5,
      "url": "https://www.amazon.com/dp/B00ZPPVNGU",
      "why": { "keyword_rank": 3, "semantic_rank": 1, "matched_terms": ["rain", "jacket", "kids"] }
    }
  ]
}
```

`engine=keyword` returns the baseline for side-by-side comparison, which is what the demo page's toggle uses.

## How it works

![Architecture: offline build, online query path, evaluation and tracking](docs/diagrams/architecture.png)

PDF and JPEG versions: [architecture.pdf](docs/diagrams/architecture.pdf), [architecture.jpg](docs/diagrams/architecture.jpg).

The build runs once. It cleans the 826,108-row dump down to 49,337 priced products, works out who each product is for, computes BM25 weights over each title and its bullet points, and embeds every title with `all-MiniLM-L6-v2`. A manifest records the dataset checksum, model and build time.

A query then takes about 2 ms inside the service:

1. **Parse.** Regular expressions pull out the budget ("under $40", "between $20 and $40") and the audience ("a 6-year-old", "my dad", "for a toddler"). Those phrases leave the search text and become filters.
2. **Filter.** The filters become one true/false flag per product, applied before any scoring. A $55 raincoat cannot reach the page for an "under $40" query, however well it matches.
3. **Retrieve twice.** BM25 finds the 100 best keyword matches among allowed products; the embedding model finds the 100 closest in meaning.
4. **Fuse.** Reciprocal rank fusion adds 1 / (60 + rank) from each list, so products both methods like rise to the top without tuning any weights.
5. **Collapse variants.** A product within cosine 0.92 of one already shown is skipped. Amazon lists each colour and size separately, and four colours of one jacket are one recommendation.
6. **Explain.** Each result carries its rank in each list and the query words it contains.

The component view, algorithms, latency budget and scaling plan are in [docs/design.md](docs/design.md). The data checks behind the cleaning rules are in [docs/data.md](docs/data.md).

## Evidence against the keyword baseline

The baseline is the same service with the parser switched off and only BM25 running over the raw query. Each row adds one stage:

| Variant | nDCG@10 | Precision@10 | Distinct relevant@10 | Constraints met | Repeats per page | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| `keyword` (baseline) | 0.643 | 0.631 | 0.606 | 63% | 0.31 | 0.6 |
| `keyword+parse` | 0.756 | 0.741 | 0.688 | 94% | 0.56 | 0.7 |
| `semantic` | 0.848 | 0.834 | 0.738 | 96% | 1.09 | 2.2 |
| `hybrid` | 0.871 | 0.856 | 0.791 | 97% | 0.69 | 2.5 |
| **`hybrid+dedup`** (shipped) | 0.849 | 0.828 | **0.825** | **97%** | **0.03** | 2.6 |

By query type, nDCG@10 for baseline against shipped: the three brief queries 0.349 → 0.645, occasion queries 0.736 → 0.841, queries with a budget or audience 0.406 → 0.831, plain keyword queries 0.928 → 1.000. The semantic pipeline is better on 20 queries, equal on 9 and worse on 3, by at most 0.07.

**How relevance is judged.** Each of the 32 queries in [eval/queries.toml](eval/queries.toml) has rules: title patterns that must match, patterns that disqualify, and the budget and audience to respect. Because the judge counts every relevant product in the catalog, nDCG uses the true ideal ranking. The rules are keyword patterns, which favours the baseline. One example from the report: the judge rejects a Merrell Moab hiking boot for *"women's waterproof hiking boots under $100"* because the title never says "hiking".

**Why the shipped variant scores below plain `hybrid` on nDCG.** The judge counts four colours of one jacket as four relevant results, so removing repeats costs nDCG. Counting each product once, the shipped variant is the best of the five. See decision 5.

**Latency.** Over HTTP on one server process (Apple M4 Max), p95 is 3.6 ms for one client, 15 ms with 8 clients at once and 65 ms with 32, against a 1.5 s budget. Reproduce with `make benchmark` while the server runs.

[docs/experiments.md](docs/experiments.md) shows how sensitive the results are to the fusion constant, the candidate count, the duplicate threshold and what text gets embedded.

## Decision log

### 1. Hybrid retrieval: BM25 plus a small local embedding model, fused by rank

**Alternatives.** Keyword search alone; embeddings alone; a hosted embedding API; an LLM that reranks or generates the answer.

**Evidence.** Embeddings alone lift nDCG@10 from 0.756 to 0.848 once constraints are parsed, and fusing them with BM25 lifts it to 0.871. BM25 supplies exact brand and product words; embeddings supply meaning ("shades" finds sunglasses, "keep my neck warm" finds scarves). Reciprocal rank fusion needs no score calibration and is flat for k between 30 and 120. `all-MiniLM-L6-v2` runs on CPU through ONNX Runtime: 0.8 ms per query and no network call, so there is no per-request cost or outage risk from a model provider. Embedding titles alone beat titles plus bullet points (0.849 against 0.809), because bullets are mostly care labels and padded keywords.

**What would change it.** A labelled set of a few hundred real queries where a retrieval-tuned model (bge-small, or one fine-tuned on Amazon's ESCI shopping queries) or a cross-encoder reranker over the top 50 gains more than about 0.03 nDCG within budget. The latency headroom is there: today's p95 uses a quarter of one percent of it.

### 2. Budget and audience are parsed by rules and enforced as hard filters before ranking

**Alternatives.** Leave "under $40" for the embedding model to interpret; filter after ranking; parse with an LLM.

**Evidence.** The parser alone moves constraint compliance from 63% to 94% and nDCG from 0.643 to 0.756. The keyword baseline ignores "$40" and "6-year-old" as meaning, and an embedding model cannot compare numbers. Filtering before ranking means a full page of valid products whenever ten exist; filtering afterwards can leave three. Rules take 0.02 ms, return the same answer every time and are covered by 27 unit tests. An LLM call would add a network round trip of hundreds of milliseconds, a cost per query and a second failure mode, with no gain on the constraint types in the brief. Audience is read on two axes: life stage restricts ("6-year-old" means children's items only), gender only excludes ("my son" removes women's and girls' items but keeps men's, because a son can be 30).

**What would change it.** Query logs showing a meaningful share of budget or audience phrasings the rules miss. The `QueryParser` interface takes an LLM-backed parser without touching anything else; I would run it with a 400 ms timeout and fall back to the rules.

### 3. Index only listings that show a price: 49,337 of 826,108

**Alternatives.** Index everything; index by popularity.

**Evidence.** Only 6.1% of listings carry a price. A budget query can only be honoured on a priced item, and the priced listings are the active part of the catalog: four times the reviews on average (59.5 against 15.3), seven times as likely to have a description (35% against 5%), and mostly listed from 2019 to 2022 where unpriced ones cluster in 2016 to 2019. It also keeps the build to about 70 seconds on a laptop.

**What would change it.** A feed with current prices for the rest. `fashion-search build --scope all` indexes every listing with no code change; exact search over 826k vectors takes about 5 ms, though the vectors then need 1.3 GB of memory.

### 4. Exact search in NumPy, no vector database

**Alternatives.** FAISS or HNSW in-process; a vector database such as Qdrant, pgvector or OpenSearch.

**Evidence.** A matrix product over 49,337 × 384 floats takes 0.7 ms. Filters stay exact: approximate indexes lose recall when a filter removes most candidates, which is exactly the "kids, under $40" case. One process, nothing else to deploy or keep in sync.

**What would change it.** A catalog past a few million products, or many replicas sharing one index. The swap is a new class behind the `Retriever` interface: an HNSW index with per-shard filters, or a managed vector database.

### 5. Collapse colour and size variants, even though it lowers nDCG

**Alternatives.** Show the ranking as is; maximal marginal relevance; group by a product family id.

**Evidence.** Without it, 0.69 results per page repeat a product already shown; with it, 0.03. Counting each product once, relevant results per page rise from 7.9 to 8.3. nDCG drops from 0.871 to 0.849 only because the judge rewards repeats. The 0.92 threshold comes from measurement, not tuning: among top results, pairs of title embeddings at 0.92 or above were mostly the same product in another colour or size, and below it only 6% were. I tried MMR first; it cost relevance and still left the four colours of one jacket on the page, because fused scores are nearly flat at the top.

**What would change it.** A product family id in the catalog feed (group by it instead of by similarity), or click data showing shoppers want colour variants as separate tiles.

## Reproducibility and tracking

Every claim in this README can be regenerated:

| Command | Produces |
|---|---|
| `make evaluate` | [docs/evaluation.md](docs/evaluation.md) and its JSON |
| `make experiments` | [docs/experiments.md](docs/experiments.md) |
| `make track` | one MLflow run per pipeline version and [docs/dashboard.html](docs/dashboard.html) |
| `make mlflow` | the MLflow UI at http://127.0.0.1:5000 |
| `make benchmark` | HTTP latency at 1, 8 and 32 concurrent clients |

[eval/versions.toml](eval/versions.toml) lists six pipeline versions, from keyword search to what ships, each adding one change and pinning its own settings. `make track` rebuilds each one from configuration and logs it to MLflow with its parameters, metrics, per-query results and the checksums of the dataset, model and query set, plus the git commit. The same runs feed a [stakeholder dashboard](docs/dashboard.html) that translates the metrics into customer terms: how often the first three results contain a good match, whether budgets are honoured, how often a search dead-ends.

![Stakeholder dashboard: customer measures by version](docs/images/dashboard.png)

## Project layout

```
src/fashion_search/
  config.py          settings with defaults, overridable by FASHION_SEARCH_* variables
  models.py          Product, Filters, ParsedQuery, Hit, SearchResult
  catalog.py         clean the raw dump, infer audience, store products
  text.py            tokenising and stemming shared by BM25 and explanations
  query_parser.py    budget and audience extraction
  embeddings.py      ONNX sentence encoder
  retrievers.py      BM25 and exact cosine retrieval
  filters.py         constraints as a boolean mask
  ranking.py         reciprocal rank fusion, variant collapse
  service.py         the pipeline
  container.py       wires the variants: the only place concrete classes meet
  indexer.py         offline build and manifest
  downloads.py       checksummed downloads
  api.py, cli.py     HTTP and command line
  web/               demo page, no build step
  evaluation/        relevance rules, metrics, report, MLflow tracking, dashboard
eval/                test queries and pipeline versions
scripts/             experiments, latency benchmark, diagram rendering
tests/               106 tests, offline, about 3 seconds
docs/                design, data checks, evaluation, experiments, dashboard, diagrams
```

## Quality

```bash
make check
```

That runs `ruff`, `mypy --strict` and 106 tests with 97% line coverage. The tests need no network, dataset or model: a small hashing encoder stands in for MiniLM. The same checks run in GitHub Actions on every push.

## Limitations and next steps

- **The test set is small and rule-judged.** 32 queries, judged by title patterns. The title-only embedding choice was made on the same queries. The next step is a few hundred queries from real search logs with human graded judgments, split into a tuning set and a held-out set.
- **Some shopper words never appear in titles.** For *"something to wear to a job interview"* sellers write "business casual" or "office", so nDCG is 0.47; BM25 still lets in two listings that mention "job". *"Men's running shoes under $50"* returns running shorts because MiniLM blurs shoes and shorts. A retrieval-tuned or ESCI-fine-tuned model, or LLM query rewriting into catalog vocabulary behind the parser interface, are the fixes to test first.
- **"Outfit" means one category today.** The beach query returns dresses, cover-ups and rompers but rarely sandals or a hat. Splitting an outfit query into item types and filling a slot for each is the natural extension.
- **Age is not matched to size.** "6-year-old" restricts to children's items but does not prefer size 6.
- **No popularity or quality signal.** A listing with one 1-star review can rank above one with 1,441 reviews. A small prior on review count and rating, tested against click data, would help.

## Data

[Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), Fashion item metadata, from the McAuley Lab at UC San Diego (Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024). The data is downloaded at build time and not redistributed here. The embedding model is [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache 2.0. Code is MIT licensed.
