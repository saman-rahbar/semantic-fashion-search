# The data

Amazon Reviews 2023, item metadata for the Amazon Fashion category, published by the McAuley Lab at UC San Diego. Every figure below was measured on the file itself.

## Is the file the right one, and complete?

| Check | Result |
|---|---|
| Source | `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Amazon_Fashion.jsonl.gz`, the download link in the brief |
| Size | 224,299,124 bytes, equal to the server's `Content-Length` (Last-Modified 16 January 2025) |
| Archive integrity | `gzip -t` passes |
| SHA-256 of the archive | `0b121c7494b0216ba3bf80adce9c79286fe08f14086966f841fe6716e1a24b73`, pinned in `config.py` |
| Decompressed | 1,422,365,805 bytes; a stream decompression of the archive and the separately extracted file have the same SHA-256 (`629dde62…`) |
| Rows | 826,108 JSON lines, all parse, 826,108 distinct `parent_asin` values |

The build refuses a dataset or model file whose checksum differs from the pinned value, and records the dataset checksum in `data/index/manifest.json`.

## What the fields contain

| Field | Coverage | Notes |
|---|---|---|
| `title` | all but 58 rows | median 14 words, often padded ("for Women Girls Teens") |
| `price` | 50,249 rows (6.1%) | min $0.01, median $19.89, 99th percentile $329.99, max $13,000 |
| `features` (bullet points) | 463,074 (56%) | up to a dozen short lines |
| `description` | 59,289 (7.2%) | |
| `categories` | **0 rows** | empty everywhere, so there is no category tree to filter on |
| `main_category` | all rows | always "AMAZON FASHION" |
| `details.Department` | 119,646 (14%) | `womens` 52,833, `mens` 19,533, `unisex-adult` 11,741, `girls` 8,229, `boys` 4,353, `unisex-child` 4,000, then spelling variants |
| `details.Age Range (Description)` | 23,485 (2.8%) | |
| `rating_number` | all rows | median 4 reviews, 90th percentile 24 |
| `images` | all but 1 row | `MAIN` variant used for the demo page |

Two consequences shaped the design. With no category field, product type has to come from text, which is what both retrievers read. With `Department` on only 14% of rows, audience comes from the title when the field is missing.

## Why only priced listings

| | Priced (50,249) | Unpriced (775,859) |
|---|---:|---:|
| Mean reviews per listing | 59.5 | 15.3 |
| Median reviews | 6 | 4 |
| Has bullet points | 77% | 55% |
| Has a description | 35% | 5% |
| Most common years first listed | 2019 to 2022 | 2016 to 2019 |

Priced listings are better described, more reviewed and newer, and they are the only listings where a budget such as "under $40" can be checked. `fashion-search build --scope all` keeps everything; a product without a price then fails any price filter rather than being guessed.

## Cleaning rules, in order

| Step | Rows removed | Rows left |
|---|---:|---:|
| All listings | | 826,108 |
| Keep listings with a price | 775,859 | 50,249 |
| Drop prices under $1, nearly all $0.01 placeholders | 134 | 50,115 |
| Merge listings with identical titles, keeping the most reviewed | 778 | **49,337** |

Each kept product stores its title, price, rating and review count, store, main image, first five bullet points (each cut at 200 characters), raw `Department` value and inferred audience.

## Who the products are for

After inference from `Department` or the title:

| Audience | Products |
|---|---:|
| women | 16,496 |
| unknown | 13,049 |
| men | 7,772 |
| unisex | 7,409 |
| girls | 1,605 |
| kids | 1,040 |
| baby | 1,032 |
| boys | 934 |

The 4,611 children's products are what a query like "rain jacket for a 6-year-old" can draw on. The evaluation's relevance rules find 29 children's rain jackets under $40 in the whole catalog, several of them colour variants of the same jacket.

## Against the dataset card

The [dataset card](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) lists 825.9K Amazon Fashion items, counted from reviews rather than from the metadata file. The file has 826,108 rows; the small gap comes from counting different things. The card's field names match the file's.
