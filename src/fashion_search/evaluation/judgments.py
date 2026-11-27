"""Relevance rules for the evaluation queries, loaded from ``eval/queries.toml``.

The audience checks here are written separately from ``catalog.infer_audience`` on
purpose. If the judge reused the system's own audience labels, the system could never
be marked wrong on audience.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from fashion_search.models import Product


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.I)


_CHILD = _rx(r"\b(kids?|child|children|toddlers?|youth|boys?|girls?|junior|little kids?|big kids?)\b")
_YOUNG = _rx(r"\b(baby|babies|infants?|newborns?|toddlers?|\d+\s*-?\s*months?|\d+m\b|[2-5]t\b)")
_GIRL = _rx(r"\bgirls?\b")
_BOY = _rx(r"\bboys?\b")
_FEMALE = _rx(r"\b(women|womens|woman|ladies|lady|female)\b")
_MALE = _rx(r"\b(men|mens|male)\b")


def _audience_ok(audience: str, text: str) -> bool:
    child = bool(_CHILD.search(text))
    girl, boy = bool(_GIRL.search(text)), bool(_BOY.search(text))
    female, male = bool(_FEMALE.search(text)), bool(_MALE.search(text))
    checks = {
        "kids": child,
        "girls": child and not (boy and not girl),
        "boys": child and not (girl and not boy),
        "toddler": bool(_YOUNG.search(text)) or child,
        "baby": bool(_YOUNG.search(text)),
        "women": female or not (male or boy or child),
        "men": male or not (female or girl or child),
    }
    if audience not in checks:
        raise ValueError(f"Unknown audience {audience!r} in query set")
    return checks[audience]


@dataclass(frozen=True)
class QuerySpec:
    id: str
    category: str
    text: str
    all_of: tuple[tuple[re.Pattern[str], ...], ...]
    none_of: tuple[re.Pattern[str], ...] = ()
    audience: str | None = None
    min_price: float | None = None
    max_price: float | None = None

    @property
    def has_constraints(self) -> bool:
        return self.audience is not None or self.min_price is not None or self.max_price is not None

    def on_topic(self, product: Product) -> bool:
        title = product.title
        if any(p.search(title) for p in self.none_of):
            return False
        return all(any(p.search(title) for p in group) for group in self.all_of)

    def meets_constraints(self, product: Product) -> bool:
        if self.max_price is not None and (product.price is None or product.price > self.max_price):
            return False
        if self.min_price is not None and (product.price is None or product.price < self.min_price):
            return False
        if self.audience is not None:
            return _audience_ok(self.audience, f"{product.title} {product.department or ''}")
        return True

    def is_relevant(self, product: Product) -> bool:
        return self.on_topic(product) and self.meets_constraints(product)


def load_queries(path: Path) -> list[QuerySpec]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    specs = []
    for entry in data["query"]:
        specs.append(
            QuerySpec(
                id=entry["id"],
                category=entry["category"],
                text=entry["text"],
                all_of=tuple(tuple(_rx(p) for p in group) for group in entry["all_of"]),
                none_of=tuple(_rx(p) for p in entry.get("none_of", [])),
                audience=entry.get("audience"),
                min_price=entry.get("min_price"),
                max_price=entry.get("max_price"),
            )
        )
    ids = [s.id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("Query ids must be unique")
    return specs
