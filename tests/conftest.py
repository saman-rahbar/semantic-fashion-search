"""Shared fixtures. Everything here runs offline in milliseconds: no model, no dataset."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from fashion_search.catalog import document_text, embedding_text
from fashion_search.domain import Audience, Product
from fashion_search.embeddings import normalise_rows
from fashion_search.query_parser import RuleBasedParser
from fashion_search.ranking import DuplicateFilter
from fashion_search.retrievers import KeywordRetriever, SemanticRetriever
from fashion_search.service import SearchService
from fashion_search.text import tokenize


class HashingEncoder:
    """A stand-in for the ONNX model: bag of stemmed words hashed into 64 dimensions.

    Texts that share words get similar vectors, which is all the tests need from it.
    """

    dimensions = 64

    def encode_documents(self, texts: Sequence[str], progress: Callable[[int], None] | None = None) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text) or ["empty"]:
                bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dimensions
                matrix[row, bucket] += 1.0
        if progress:
            progress(len(texts))
        return normalise_rows(matrix)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_documents([text])[0]


def make_product(
    pid: str, title: str, price: float | None = 20.0, audience: Audience = Audience.UNKNOWN, **kw
) -> Product:
    return Product(
        id=pid,
        title=title,
        price=price,
        rating=kw.get("rating", 4.5),
        rating_count=kw.get("rating_count", 10),
        store=kw.get("store", "Test Store"),
        audience=audience,
        image_url=kw.get("image_url"),
        features=tuple(kw.get("features", ())),
        department=kw.get("department"),
    )


# Long enough that adding a colour barely moves the embedding, as with real listings.
LONG_JACKET = (
    "Waterproof Rain Jacket Hooded Lightweight Packable Breathable Windproof Shell Coat for School Travel Outdoor"
)


@pytest.fixture
def products() -> list[Product]:
    return [
        make_product("K1", f"Kids {LONG_JACKET}", 29.99, Audience.KIDS),
        make_product("K2", f"Kids {LONG_JACKET} (Blue)", 29.99, Audience.KIDS),
        make_product("K3", "Girls Lightweight Raincoat", 55.00, Audience.GIRLS),
        make_product("K4", "Boys Rain Poncho", 12.50, Audience.BOYS),
        make_product("A1", "Men's Waterproof Rain Jacket", 35.00, Audience.MEN),
        make_product("A2", "Women's Packable Rain Jacket", 39.00, Audience.WOMEN),
        make_product("B1", "Women's Bikini Set Beach Swimwear", 24.00, Audience.WOMEN),
        make_product("B2", "Floral Beach Cover Up Dress", 19.00, Audience.UNKNOWN),
        make_product("B3", "Straw Sun Hat for the Beach", 15.00, Audience.UNISEX),
        make_product("W1", "Satin Cocktail Dress for Wedding Guest", 48.00, Audience.WOMEN),
        make_product("W2", "Men's Slim Fit Suit Blazer", 89.00, Audience.MEN),
        make_product("S1", "Leather Belt with Silver Buckle", 18.00, Audience.MEN),
        make_product("S2", "Cotton Crew T-Shirt 3 Pack", 22.00, Audience.UNISEX),
        make_product("N1", "Vintage Brooch", None, Audience.UNKNOWN),
    ]


@pytest.fixture
def encoder() -> HashingEncoder:
    return HashingEncoder()


@pytest.fixture
def vectors(products: list[Product], encoder: HashingEncoder) -> np.ndarray:
    return encoder.encode_documents([embedding_text(p) for p in products])


@pytest.fixture
def keyword(products: list[Product]) -> KeywordRetriever:
    return KeywordRetriever.build([document_text(p) for p in products])


@pytest.fixture
def service(products, keyword, vectors, encoder) -> SearchService:
    return SearchService(
        products,
        RuleBasedParser(),
        [keyword, SemanticRetriever(vectors, encoder)],
        stages=[DuplicateFilter(vectors)],
        candidates=20,
    )


@pytest.fixture
def raw_dump(tmp_path: Path) -> Path:
    """A miniature version of the Amazon metadata file, gzipped like the real one."""
    import gzip

    rows = [
        {
            "parent_asin": "R1",
            "title": "Kids Rain Jacket",
            "price": 25.0,
            "rating_number": 5,
            "average_rating": 4.4,
            "features": ["Waterproof"],
            "details": {"Department": "Boys"},
            "images": [{"variant": "MAIN", "large": "https://img/r1.jpg"}],
            "store": "Brand",
        },
        {
            "parent_asin": "R2",
            "title": "Kids Rain Jacket",
            "price": 27.0,
            "rating_number": 50,
            "average_rating": 4.6,
            "features": [],
            "details": {},
            "images": [],
            "store": "Brand",
        },
        {
            "parent_asin": "R3",
            "title": "Women's Summer Dress",
            "price": 0.01,
            "rating_number": 3,
            "average_rating": 4.0,
            "features": [],
            "details": {},
            "images": [],
            "store": None,
        },
        {
            "parent_asin": "R4",
            "title": "   ",
            "price": 10.0,
            "rating_number": 1,
            "average_rating": 5.0,
            "features": [],
            "details": {},
            "images": [],
            "store": None,
        },
        {
            "parent_asin": "R5",
            "title": "Men's Leather Belt",
            "price": None,
            "rating_number": 9,
            "average_rating": 4.1,
            "features": [],
            "details": {"Department": "mens"},
            "images": [],
            "store": "X",
        },
        {
            "parent_asin": "R6",
            "title": "Beach Sun Hat",
            "price": 14.0,
            "rating_number": 2,
            "average_rating": 3.9,
            "features": ["UPF 50"],
            "details": {},
            "images": [],
            "store": "Y",
        },
    ]
    path = tmp_path / "meta.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path
