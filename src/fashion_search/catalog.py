"""Turn the raw Amazon metadata dump into a clean product list, and store it.

Cleaning rules, each one measured on the 826,108-row dump (see docs/data.md):

* drop rows with no title (58 rows);
* drop prices under $1, which are almost all $0.01 placeholders (134 rows);
* by default keep only listings that show a price (50,249 rows, 6.1%);
* collapse listings whose titles are identical, keeping the most reviewed (778 rows).
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from fashion_search.models import Audience, Product

MIN_PRICE = 1.0
MAX_FEATURES = 5
MAX_FEATURE_CHARS = 200

_SPACE = re.compile(r"\s+")


def read_records(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects from a ``.jsonl`` or ``.jsonl.gz`` file."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def build_catalog(records: Iterable[Mapping[str, Any]], *, require_price: bool = True) -> list[Product]:
    best: dict[str, Product] = {}
    for record in records:
        product = product_from_record(record)
        if product is None or (require_price and product.price is None):
            continue
        key = product.title.lower()
        current = best.get(key)
        if current is None or product.rating_count > current.rating_count:
            best[key] = product
    return list(best.values())


def product_from_record(record: Mapping[str, Any]) -> Product | None:
    title = _clean(record.get("title"))
    if not title:
        return None
    details = record.get("details") or {}
    features = tuple(_clean(f)[:MAX_FEATURE_CHARS] for f in (record.get("features") or [])[:MAX_FEATURES] if _clean(f))
    return Product(
        id=str(record["parent_asin"]),
        title=title,
        price=_price(record.get("price")),
        rating=record.get("average_rating"),
        rating_count=int(record.get("rating_number") or 0),
        store=_clean(record.get("store")) or None,
        audience=infer_audience(title, details.get("Department")),
        image_url=_main_image(record.get("images") or []),
        features=features,
        department=_clean(details.get("Department")) or None,
    )


def document_text(product: Product) -> str:
    """What the keyword index sees: the title, then the seller's bullet points."""
    return ". ".join((product.title, *product.features))


def embedding_text(product: Product) -> str:
    """What the embedding model sees: the title alone.

    Bullet points are mostly care instructions and keyword padding, and averaging them
    into the vector diluted it: see the "What text to embed" table in docs/experiments.md.
    """
    return product.title


# --- Audience ---------------------------------------------------------------------------

_DEPARTMENTS = {
    "womens": Audience.WOMEN,
    "women": Audience.WOMEN,
    "female": Audience.WOMEN,
    "mens": Audience.MEN,
    "men": Audience.MEN,
    "male": Audience.MEN,
    "girls": Audience.GIRLS,
    "boys": Audience.BOYS,
    "baby girls": Audience.BABY,
    "baby boys": Audience.BABY,
    "unisex baby": Audience.BABY,
    "baby": Audience.BABY,
    "unisex child": Audience.KIDS,
    "unisex kids": Audience.KIDS,
    "kids": Audience.KIDS,
    "unisex adult": Audience.UNISEX,
    "unisex adults": Audience.UNISEX,
    "unisex": Audience.UNISEX,
    "adult": Audience.UNISEX,
}

_TITLE_CUES = {
    "women": re.compile(r"\b(women|womens|woman|ladies|lady)\b"),
    "men": re.compile(r"\b(men|mens|male|gentlemen)\b"),
    "girls": re.compile(r"\bgirls?\b"),
    "boys": re.compile(r"\bboys?\b"),
    "baby": re.compile(r"\b(baby|babies|infants?|newborns?)\b"),
    "kids": re.compile(r"\b(kids?|child|children|toddlers?|youth|little kids?|big kids?)\b"),
    "unisex": re.compile(r"\b(unisex|adults?)\b"),
}


def infer_audience(title: str, department: object = None) -> Audience:
    """Who a product is for, from Amazon's Department field when present, else the title.

    When a title names both an adult and a child audience ("Earrings for Women Girls")
    the adult reading wins: on Amazon that phrasing is keyword padding on adult items.
    """
    if isinstance(department, str):
        key = re.sub(r"[^a-z ]", " ", department.lower().replace("'", "")).strip()
        key = _SPACE.sub(" ", key)
        if key in _DEPARTMENTS:
            return _DEPARTMENTS[key]

    text = title.lower().replace("'", "")
    cue = {name: bool(pattern.search(text)) for name, pattern in _TITLE_CUES.items()}
    adult = cue["women"] or cue["men"]
    if not adult:
        for name, audience in (
            ("baby", Audience.BABY),
            ("girls", Audience.GIRLS),
            ("boys", Audience.BOYS),
            ("kids", Audience.KIDS),
        ):
            if cue[name]:
                return audience
    if cue["women"] and cue["men"]:
        return Audience.UNISEX
    if cue["women"]:
        return Audience.WOMEN
    if cue["men"]:
        return Audience.MEN
    if cue["unisex"]:
        return Audience.UNISEX
    return Audience.UNKNOWN


# --- Storage ----------------------------------------------------------------------------


def save_products(products: Iterable[Product], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for product in products:
            handle.write(json.dumps(product.to_dict(), ensure_ascii=False) + "\n")


def load_products(path: Path) -> list[Product]:
    with path.open(encoding="utf-8") as handle:
        return [Product.from_dict(json.loads(line)) for line in handle if line.strip()]


# --- Field cleaning ---------------------------------------------------------------------


def _clean(value: object) -> str:
    return _SPACE.sub(" ", value).strip() if isinstance(value, str) else ""


def _price(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if value >= MIN_PRICE else None


def _main_image(images: list[Mapping[str, Any]]) -> str | None:
    for image in images:
        if image.get("variant") == "MAIN":
            return image.get("large") or image.get("hi_res")
    return images[0].get("large") if images else None
