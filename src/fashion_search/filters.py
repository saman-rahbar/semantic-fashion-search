"""The shopper's rules (budget, audience) as a yes or no flag per product, set before scoring.

Filtering first, rather than dropping results afterwards, means a query such as
"rain jacket for a 6-year-old under $40" ranks only the products that qualify, and a
full page of results comes back whenever enough of them exist.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from fashion_search.domain import Audience, Filters, Product

_AUDIENCE_CODES = {audience: code for code, audience in enumerate(Audience)}


class CatalogFilter:
    def __init__(self, products: Sequence[Product]) -> None:
        self._price = np.array([p.price if p.price is not None else np.nan for p in products], dtype=np.float32)
        self._audience = np.array([_AUDIENCE_CODES[p.audience] for p in products], dtype=np.int8)

    def mask(self, filters: Filters) -> np.ndarray | None:
        """Rows that satisfy every constraint, or None when there is nothing to enforce.

        A product with no listed price fails any price constraint: we cannot show a
        shopper something we cannot confirm is within budget.
        """
        if filters.is_empty:
            return None
        allowed = np.ones(len(self._price), dtype=bool)
        if filters.max_price is not None:
            allowed &= self._price <= filters.max_price
        if filters.min_price is not None:
            allowed &= self._price >= filters.min_price
        if filters.audiences is not None:
            codes = [_AUDIENCE_CODES[a] for a in filters.audiences]
            allowed &= np.isin(self._audience, codes)
        return allowed
