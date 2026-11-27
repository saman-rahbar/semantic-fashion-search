"""Plain data types shared by every layer. No behaviour beyond simple helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Audience(StrEnum):
    WOMEN = "women"
    MEN = "men"
    UNISEX = "unisex"
    GIRLS = "girls"
    BOYS = "boys"
    KIDS = "kids"
    BABY = "baby"
    UNKNOWN = "unknown"


CHILD_AUDIENCES = frozenset({Audience.GIRLS, Audience.BOYS, Audience.KIDS, Audience.BABY})


@dataclass(frozen=True, slots=True)
class Product:
    id: str
    title: str
    price: float | None
    rating: float | None
    rating_count: int
    store: str | None
    audience: Audience
    image_url: str | None
    features: tuple[str, ...] = ()
    department: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "price": self.price,
            "rating": self.rating,
            "rating_count": self.rating_count,
            "store": self.store,
            "audience": self.audience.value,
            "image_url": self.image_url,
            "features": list(self.features),
            "department": self.department,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Product:
        return cls(
            id=data["id"],
            title=data["title"],
            price=data.get("price"),
            rating=data.get("rating"),
            rating_count=data.get("rating_count", 0),
            store=data.get("store"),
            audience=Audience(data.get("audience", "unknown")),
            image_url=data.get("image_url"),
            features=tuple(data.get("features", ())),
            department=data.get("department"),
        )


@dataclass(frozen=True, slots=True)
class Filters:
    """Hard constraints. A product that fails any of them is never returned."""

    min_price: float | None = None
    max_price: float | None = None
    audiences: frozenset[Audience] | None = None

    @property
    def is_empty(self) -> bool:
        return self.min_price is None and self.max_price is None and self.audiences is None


@dataclass(frozen=True, slots=True)
class ParsedQuery:
    """What the parser understood: free text to match, plus constraints to enforce."""

    raw: str
    text: str
    filters: Filters = field(default_factory=Filters)
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Hit:
    product: Product
    score: float
    ranks: Mapping[str, int]
    matched_terms: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SearchResult:
    query: ParsedQuery
    hits: tuple[Hit, ...]
    took_ms: float
