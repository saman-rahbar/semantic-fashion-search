# Design

Components, request flow, algorithms, configuration and how to extend it. The system view is [diagrams/architecture.pdf](diagrams/architecture.pdf).

## Components

![Components and interfaces](diagrams/components.png)

`SearchService` depends on four small interfaces. `container.py` is the only module that picks concrete classes, so the keyword baseline and the shipped system are the same service wired differently.

| Interface | Methods | Implementations |
|---|---|---|
| `QueryParser` | `parse(query)` | `RuleBasedParser`, `PassthroughParser` (baseline) |
| `Retriever` | `retrieve(text, k, allowed)` | `KeywordRetriever` (BM25), `SemanticRetriever` (cosine) |
| `ResultStage` | `apply(ranked, limit)` | `DuplicateFilter` |
| `Encoder` | `encode_documents(texts)`, `encode_query(text)` | `OnnxEncoder` for any model in `models.toml` |

## A request

```mermaid
sequenceDiagram
    participant S as Shopper
    participant P as RuleBasedParser
    participant F as CatalogFilter
    participant K as KeywordRetriever
    participant E as SemanticRetriever
    participant R as ranking.py
    S->>P: "rain jacket for a 6-year-old under $40"
    P-->>S: text "rain jacket for a kids", price ≤ 40, audience kids/girls/boys
    S->>F: mask(filters)
    F-->>S: 3,080 of 49,337 products allowed
    S->>K: top 100 by BM25
    S->>E: top 100 by cosine
    S->>R: reciprocal rank fusion, then DuplicateFilter
    R-->>S: 10 results, each with its ranks and matched words
```

Stage times, Apple M4 Max, 640 queries:

| Stage | p50 ms | p95 ms |
|---|---:|---:|
| Parse | 0.02 | 0.03 |
| Filter mask | 0.00 | 0.36 |
| BM25 | 0.18 | 0.33 |
| Embed query and cosine over 49,337 vectors | 1.5 | 1.7 |
| Fusion | 0.05 | 0.07 |
| Drop repeats | 0.06 | 0.08 |

About 2 ms in process, 3.6 ms p95 over HTTP, against a 1,500 ms budget.

## Algorithms

**Text.** Lower-case, unify spellings (`t-shirt` → `tshirt`), drop possessives and stopwords, Snowball stemmer. One tokenizer serves the index, queries and explanations.

**Budget.** Ordered patterns for ranges, ceilings, floors and "around $X" (±20%). Numbers followed by units (years, lbs, inches) are not prices, and floors need a `$`, so "women over 50" stays an age.

**Audience.** Two axes. A life stage restricts (age under 2 baby, under 4 toddler, under 13 child; words such as "kid", "toddler", "girl"). A gender only excludes the other gender ("my son" removes women's and girls' items, keeps men's). An explicit age wins; mixed adult and child words cancel the stage. Product audience comes from Amazon's Department when recognised, otherwise the title, with adult cues winning over padding such as "for Women Girls".

**BM25**, k₁ = 1.2, b = 0.75, over title and bullet points. Weights are precomputed into a sparse matrix, so a query is a column slice and a sum:

$$\mathrm{score}(d) = \sum_{t \in q} \mathrm{idf}(t) \cdot \frac{f(t,d)\,(k_1+1)}{f(t,d) + k_1\left(1 - b + b\,\frac{|d|}{\mathrm{avgdl}}\right)}$$

**Embeddings.** all-MiniLM-L6-v2 through ONNX Runtime: titles only, 128 tokens, mean pooling, unit length. Exact search is one matrix-vector product. Titles beat titles plus bullets (nDCG 0.849 against 0.809).

**Reciprocal rank fusion**, k = 60 (Cormack, Clarke and Büttcher, 2009). Results are flat for k between 30 and 120.

$$\mathrm{RRF}(d) = \sum_{r} \frac{1}{k + \mathrm{rank}_r(d)}$$

**Drop repeats.** Skip a result whose title embedding is within cosine 0.92 of one already shown. Measured on the top 30 results of every test query, with `repeat_flags` deciding whether two titles are the same product:

| Cosine | Pairs | Same product |
|---|---:|---:|
| 0.85 to 0.92 | 109 | 6 (6%) |
| 0.92 to 0.96 | 35 | 24 (69%) |
| 0.96 and above | 70 | 63 (90%) |

Full table in [notebooks/02_retrieval_experiments.ipynb](../notebooks/02_retrieval_experiments.ipynb).

## Build

`fashion-search build [--model NAME]` checks the model, downloads anything missing with checksum verification, cleans the catalog ([data.md](data.md)), builds the BM25 matrix and writes `vectors/<model>.npy` and `manifest.json`. About 70 seconds for MiniLM. A second model's vectors are added beside the first; if the catalog changes, other models' vectors are removed.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `FASHION_SEARCH_HOME` | `data` | data, models, index and MLflow runs |
| `FASHION_SEARCH_MODEL` | `minilm` | embedding model to search with |
| `FASHION_SEARCH_MODELS_FILE` | `models.toml` | model registry |
| `FASHION_SEARCH_CATALOG_SCOPE` | `priced` | `priced` or `all` listings |
| `FASHION_SEARCH_CANDIDATES` | `100` | results taken from each retriever |
| `FASHION_SEARCH_RRF_K` | `60` | fusion constant |
| `FASHION_SEARCH_DUPLICATE_THRESHOLD` | `0.92` | cosine at which a result is a repeat |
| `HF_ENDPOINT` | `https://huggingface.co` | Hugging Face mirror, if any |
| `MLFLOW_TRACKING_URI` | `sqlite:///data/mlflow/mlflow.db` | where runs are logged |

## Extending it

| To add | Write | Register |
|---|---|---|
| An ONNX embedding model | nothing | an entry in `models.toml`, then `fashion-search build --model NAME` |
| A model run another way (PyTorch, an API) | a class with the two `Encoder` methods | `embeddings.ENCODERS`, and `kind` in `models.toml` |
| A retriever, such as a vector database | a class with `retrieve` | `Artifacts.retriever` and a `Variant` |
| A reranker or review boost | a class with `apply` | a `Variant` flag and `build_service` |
| An LLM query reader with a rule fallback | a class with `parse` | `build_service` |

Measure each addition with `make trial` (models) or a new entry in `eval/versions.toml` and `make track`.

## Production

- **Startup and health.** The index loads in under a second; `/api/health` reports the product count and manifest, and backs the Docker health check.
- **Capacity.** About 450 MB per process. One process served 32 concurrent clients at 65 ms p95 (about 680 requests a second). Processes share nothing; scale by adding replicas.
- **Failure modes.** A missing index stops startup with the command to run; a changed data or model file fails the build on checksum; impossible constraints return an empty list.
- **Catalog updates.** Build into a new directory, point `FASHION_SEARCH_HOME` at it, roll the replicas.

## Growing it

| When | Change |
|---|---|
| Real query logs exist | Human-graded judgments with a held-out split; click metrics |
| Vocabulary gaps dominate | Encoder fine-tuned on shopping queries; LLM query rewriting with a time limit |
| Top-of-page precision matters most | Cross-encoder rerank of the top 50 |
| Catalog past a few million items | HNSW or a vector database with filtered search |
| Catalog gets a product family id | Group variants by id instead of similarity |
