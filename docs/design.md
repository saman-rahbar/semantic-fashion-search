# Design

This document goes one level below the README: the components and their interfaces, what happens during a request, each algorithm with its parameters, the latency budget, and how the design would grow. The macro view is [diagrams/architecture.pdf](diagrams/architecture.pdf).

## Components

![Components and interfaces](diagrams/components.png)

The pipeline in `service.py` depends on four small interfaces:

| Interface | Methods | Implementations |
|---|---|---|
| `QueryParser` | `parse(query) → ParsedQuery` | `RuleBasedParser`, `PassthroughParser` (the baseline) |
| `Retriever` | `retrieve(text, k, allowed) → Ranked` | `KeywordRetriever` (BM25), `SemanticRetriever` (cosine) |
| `ResultStage` | `apply(ranked, limit) → Ranked` | `DuplicateFilter` |
| `Encoder` | `encode_documents(texts)`, `encode_query(text)` | `OnnxEncoder`, and a hashing encoder in the tests |

`container.py` is the only module that chooses concrete classes. A pipeline variant there is a four-field description (which retrievers, whether to read constraints, whether to drop repeats), and the embedding model is a setting resolved through `model_registry.py`. It loads the index once and builds a `SearchService` per variant. The keyword baseline and the shipped system differ only in that wiring, which is why the evaluation compares like with like.

```mermaid
classDiagram
    class SearchService {
        +search(query, limit) SearchResult
    }
    class QueryParser {
        <<protocol>>
        +parse(query) ParsedQuery
    }
    class Retriever {
        <<protocol>>
        +retrieve(text, k, allowed) Ranked
    }
    class ResultStage {
        <<protocol>>
        +apply(ranked, limit) Ranked
    }
    class Encoder {
        <<protocol>>
        +encode_documents(texts) ndarray
        +encode_query(text) ndarray
    }
    SearchService --> QueryParser
    SearchService --> "1..n" Retriever
    SearchService --> "0..n" ResultStage
    SearchService --> CatalogFilter
    ResultStage <|.. DuplicateFilter
    QueryParser <|.. RuleBasedParser
    QueryParser <|.. PassthroughParser
    Retriever <|.. KeywordRetriever
    Retriever <|.. SemanticRetriever
    SemanticRetriever --> Encoder
    Encoder <|.. OnnxEncoder
```

## A request, step by step

```mermaid
sequenceDiagram
    participant S as Shopper
    participant A as api.py
    participant P as RuleBasedParser
    participant F as CatalogFilter
    participant K as KeywordRetriever
    participant E as SemanticRetriever
    participant R as ranking.py
    S->>A: GET /api/search?q=rain jacket for a 6-year-old under $40
    A->>P: parse(query)
    P-->>A: text "rain jacket for a kids", price ≤ 40, audience ∈ {kids, girls, boys}
    A->>F: mask(filters)
    F-->>A: 49,337 booleans, 3,080 true
    A->>K: retrieve(text, 100, mask)
    A->>E: retrieve(text, 100, mask)
    K-->>A: up to 100 rows with BM25 scores
    E-->>A: up to 100 rows with cosine scores
    A->>R: reciprocal_rank_fusion, then DuplicateFilter
    R-->>A: 10 rows
    A-->>S: JSON: interpretation, results, why each one
```

Measured stage times on an Apple M4 Max, single thread, over 640 queries:

| Stage | p50 ms | p95 ms |
|---|---:|---:|
| Parse the query | 0.02 | 0.03 |
| Build the filter mask | 0.00 | 0.36 |
| BM25 over the allowed rows | 0.18 | 0.33 |
| Embed the query (MiniLM, ONNX, CPU) | 0.81 | 0.93 |
| Cosine against 49,337 vectors | 0.72 | 0.88 |
| Reciprocal rank fusion | 0.05 | 0.07 |
| Collapse variants | 0.06 | 0.08 |

The whole search takes about 2 ms in process and 3.6 ms at p95 over HTTP. The 1.5 s budget in the brief leaves room for a reranker or an LLM step if the evidence ever justifies one.

## Algorithms

### Text normalisation (`text.py`)

Lower-case, unify spellings that sellers and shoppers write differently (`t-shirt`, `t shirt` and `tee shirt` become `tshirt`; `cover-up` becomes `coverup`), drop possessives (`women's` → `women`), remove English stopwords plus conversational filler (`need`, `want`, `looking`, `something`), then apply the Snowball (Porter 2) stemmer. The same function feeds the BM25 index, BM25 queries and the "matched words" explanation, so all three agree.

### Query parsing (`query_parser.py`)

**Budget.** Ordered regular expressions recognise ranges (`between $20 and $40`, `$20-$40`), ceilings (`under`, `below`, `less than`, `up to`, `$40 or less`), floors (`over $100`, `$100 and up`, which require a dollar sign so that "women over 50" stays an age) and `around $50`, read as ±20%. A look-ahead rejects numbers followed by units such as years, months, lbs or inches, so "under 5 years" is not a price.

**Audience.** Two independent axes:

| Cue | Life stage | Gender |
|---|---|---|
| `6-year-old`, `aged 7`, `10 yo` | from the age: under 2 baby, under 4 toddler, under 13 child, 18 and over adult | |
| `baby`, `infant`, `newborn` | baby | |
| `toddler` | toddler | |
| `kid`, `child`, `children` | child | |
| `girl`, `boy` | child | female, male |
| `women's`, `ladies`, `wife`, `mom` | adult | female |
| `men's`, `husband`, `dad`, `guys` | adult | male |
| `daughter`, `niece`, `she`, `her` | | female |
| `son`, `nephew`, `he`, `him` | | male |

A stage restricts the allowed audiences (child means kids, girls or boys). A gender only removes the other gender, because most adult listings never state one. An explicit age beats words; adult and child words together cancel the stage ("pajamas for mom and her baby"). The matched phrase is removed from the search text, and an age becomes the word for its stage, so "a 6-year-old" becomes "kids".

### Product audience (`catalog.infer_audience`)

Amazon's `Department` field is used when it is recognised (it is present on 14% of listings, for example `womens`, `unisex-child`, `baby-girls`). Otherwise the title decides. When a title names an adult and a child audience together, such as "Earrings for Women Girls", the adult reading wins: on Amazon that phrasing is keyword padding on adult items. A product whose audience cannot be read is `unknown`; it passes adult and gender filters and fails child filters, because children's items are almost always labelled as such.

### BM25 (`retrievers.KeywordRetriever`)

For a query with terms *q* and a product *d*:

$$
\mathrm{score}(d) = \sum_{t \in q} \mathrm{idf}(t) \cdot \frac{f(t,d)\,(k_1+1)}{f(t,d) + k_1\left(1 - b + b\,\frac{|d|}{\mathrm{avgdl}}\right)},
\qquad \mathrm{idf}(t) = \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)
$$

with *k₁* = 1.2 and *b* = 0.75. Every product-term weight is computed at build time into a sparse column matrix, so a query is a column slice and a row sum. The indexed text is the title followed by the first five bullet points.

### Embeddings (`embeddings.py`, `retrievers.SemanticRetriever`)

`all-MiniLM-L6-v2`: 6 layers, 384 dimensions, trained on about a billion sentence pairs. Inputs are truncated to 128 tokens, token vectors are mean-pooled over the attention mask and scaled to unit length, so cosine similarity is a dot product. Products are embedded by title only; [experiments.md](experiments.md) shows titles beat titles plus bullets (nDCG@10 0.849 against 0.809), which matches the intuition that bullets are mostly care instructions and keyword padding that dilute a mean-pooled vector. Search is exact: one matrix-vector product over all products, then the filter mask, then a partial sort for the top 100.

### Reciprocal rank fusion (`ranking.reciprocal_rank_fusion`)

$$
\mathrm{RRF}(d) = \sum_{r \in \text{retrievers}} \frac{1}{k + \mathrm{rank}_r(d)}, \qquad k = 60
$$

Only ranks are used, so BM25's unbounded scores and cosine similarities never need a common scale. k = 60 comes from Cormack, Clarke and Büttcher (SIGIR 2009). Results are flat for k from 30 to 120 and for 100 or more candidates per retriever.

### Collapsing colour and size variants (`ranking.DuplicateFilter`)

Walk the fused ranking; skip a product whose title embedding has cosine of 0.92 or more with any product already kept; stop at the page size. The threshold comes from the top 30 results of every evaluation query, comparing embedding similarity with whether two titles are the same once colour and size words are removed:

| Cosine band | Pairs | Same product, other colour or size |
|---|---:|---:|
| 0.80 to 0.85 | 247 | 1 (0.4%) |
| 0.85 to 0.90 | 91 | 5 (5%) |
| 0.90 to 0.92 | 18 | 1 (6%) |
| 0.92 to 0.94 | 8 | 4 (50%) |
| 0.94 to 0.96 | 27 | 20 (74%) |
| 0.96 to 0.98 | 32 | 26 (81%) |
| 0.98 and above | 38 | 37 (97%) |

"Same product" is the evaluation's own `repeat_flags` check: the two titles share at least 80% of their words once bracketed details, sizes and numbers are removed. Across all pairs at 0.92 or above, 83% are the same product; below 0.92, 6% or fewer per band. The 0.92 to 0.94 band is small, so the edge is approximate, and the experiments show results barely move between 0.88 and 0.92. The table is reproduced in [notebooks/02_retrieval_experiments.ipynb](../notebooks/02_retrieval_experiments.ipynb).

### Explanations

Each hit carries its rank in each retriever's list and the query words (after stemming) that appear in the product's text. The demo page turns that into a line such as *"Why: mentions rain, jacket, kids · meaning match #1 · keyword match #3"*.

## Offline build

`fashion-search build` runs [indexer.py](../src/fashion_search/indexer.py):

1. Check the chosen model (downloading it if it comes from a URL), then the dataset; refuse either if its SHA-256 differs from the pinned value.
2. Stream the gzipped JSON lines, clean them (rules and counts in [data.md](data.md)) and write `products.jsonl`.
3. Compute BM25 weights over title plus bullets and save the sparse matrix and vocabulary.
4. Embed every title and save `vectors/<model>.npy` (49,337 × 384 float32, 76 MB for MiniLM).
5. Update `manifest.json`: dataset checksum, catalog checksum, scope, product and audience counts, and an entry per model with its build time.

Building with a second model adds its vectors beside the first. If the catalog itself changes, the vectors of every other model are deleted, since their rows would no longer match the products.

On an M4 Max the build takes about 70 seconds, nearly all of it embedding.

## Configuration

Every setting has a working default and an environment variable:

| Variable | Default | Meaning |
|---|---|---|
| `FASHION_SEARCH_HOME` | `data` | where raw data, models, index and MLflow runs live |
| `FASHION_SEARCH_MODEL` | `minilm` | which embedding model to search with |
| `FASHION_SEARCH_MODELS_FILE` | `models.toml` | where extra models are registered |
| `FASHION_SEARCH_CATALOG_SCOPE` | `priced` | `priced` or `all` listings |
| `FASHION_SEARCH_CANDIDATES` | `100` | rows taken from each retriever before fusion |
| `FASHION_SEARCH_RRF_K` | `60` | fusion constant |
| `FASHION_SEARCH_DUPLICATE_THRESHOLD` | `0.92` | cosine at which a result counts as a variant |
| `FASHION_SEARCH_DATASET_URL`, `..._SHA256` | McAuley Lab URL | dataset source and checksum |
| `MLFLOW_TRACKING_URI` | `sqlite:///data/mlflow/mlflow.db` | where `track` logs runs |

## Extending it

| To add | Write | Register |
|---|---|---|
| An embedding model exported to ONNX | nothing | an entry in `models.toml` (`url` and `sha256`, or `path`; `pooling`; any prefixes), then `fashion-search build --model <name>` |
| A model run some other way (PyTorch, a hosted API) | a class with `encode_documents` and `encode_query` | one line in `embeddings.ENCODERS`, and `kind = "<name>"` in its `models.toml` entry |
| A retriever, such as a vector database | a class with `name` and `retrieve` | one branch in `Artifacts.retriever` and a `Variant` that lists it |
| A step after ranking, such as a reranker or a review-count boost | a class with `apply` | a flag on `Variant` and one line in `build_service` |
| A different query reader, such as an LLM with a rule fallback | a class with `parse` | the parser choice in `build_service` |

Every addition is then measured the same way: add a version to `eval/versions.toml` (or run `make trial MODELS=...` for models) and compare it with the baseline in MLflow and on the dashboard.

## Running it in production

- **Startup.** The index loads in under a second, and the server accepts requests only once it has. `/api/health` reports the product count and the build manifest; the Docker image uses it as its health check.
- **Memory.** About 450 MB per process, most of it the ONNX runtime, the product records and the vectors. Processes share nothing, so scaling out is adding replicas behind a load balancer.
- **Throughput.** One process served 32 concurrent clients at 65 ms p95, roughly 680 requests a second. More uvicorn workers or replicas raise that linearly.
- **Logs.** One line per search with engine, latency and hit count. The query text is logged for debugging; in a real deployment it should be hashed or sampled under the retention policy.
- **Failure modes.** A missing index stops startup with a message naming the command to run. A changed dataset or model file fails the build on checksum. An over-tight filter returns an empty list rather than results that break the shopper's constraint.
- **Updating the catalog.** Rebuild into a new directory, point `FASHION_SEARCH_HOME` at it and roll the replicas. The manifest says exactly which data each replica serves.

## Growing it

| When | Change | Where |
|---|---|---|
| Real query logs exist | Human-graded judgments, a held-out split, click-based metrics | `eval/` |
| Vocabulary gaps dominate failures | ESCI-fine-tuned or retrieval-tuned encoder; LLM query rewriting with a timeout and rule fallback | `Encoder`, `QueryParser` |
| Precision at the top matters most | Cross-encoder rerank of the fused top 50, an estimated 30 to 60 ms on CPU | a stage after fusion |
| Catalog past a few million items | HNSW index or a vector database with filtered search | a new `Retriever` |
| Catalog gets a product family id | Group variants by id instead of by similarity | `ranking.py` |
| "Outfit" queries | Split into item types, fill one slot per type | between parser and retrieval |
