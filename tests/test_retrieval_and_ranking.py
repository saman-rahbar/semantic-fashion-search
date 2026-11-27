import numpy as np
import pytest

from fashion_search.domain import Audience, Filters
from fashion_search.filters import CatalogFilter
from fashion_search.ranking import DuplicateFilter, reciprocal_rank_fusion
from fashion_search.retrievers import KeywordRetriever, Ranked, SemanticRetriever, top_k


def ids_of(products, ranked):
    return [products[i].id for i in ranked.ids]


# --- BM25 ---------------------------------------------------------------------------------


def test_keyword_retriever_finds_matching_titles(products, keyword):
    assert set(ids_of(products, keyword.retrieve("beach", 10))) == {"B1", "B2", "B3"}


def test_rare_terms_outweigh_common_ones():
    index = KeywordRetriever.build(["red shirt", "red dress", "red hat", "blue raincoat"])
    assert index.retrieve("red raincoat", 4).ids[0] == 3


def test_longer_documents_are_normalised():
    index = KeywordRetriever.build(["belt", "belt with many other words that dilute the match"])
    assert index.retrieve("belt", 2).ids.tolist() == [0, 1]


def test_unknown_words_return_nothing(keyword):
    assert len(keyword.retrieve("xylophone", 5)) == 0


def test_allowed_mask_is_respected(products, keyword):
    allowed = np.array([p.audience is Audience.KIDS for p in products])
    assert set(ids_of(products, keyword.retrieve("rain jacket", 10, allowed))) == {"K1", "K2"}


def test_keyword_index_round_trips_through_disk(keyword, tmp_path):
    keyword.save(tmp_path / "kw")
    loaded = KeywordRetriever.load(tmp_path / "kw")
    assert loaded.retrieve("rain jacket", 5).ids.tolist() == keyword.retrieve("rain jacket", 5).ids.tolist()


# --- Embeddings ---------------------------------------------------------------------------


def test_semantic_retriever_ranks_by_cosine(products, vectors, encoder):
    retriever = SemanticRetriever(vectors, encoder)
    assert ids_of(products, retriever.retrieve("rain poncho for boys", 1)) == ["K4"]


def test_top_k_orders_and_masks():
    scores = np.array([0.1, 0.9, 0.5, 0.7], dtype=np.float32)
    assert top_k(scores, 2).ids.tolist() == [1, 3]
    assert top_k(scores, 2, np.array([True, False, True, False])).ids.tolist() == [2, 0]
    assert len(top_k(scores, 3, np.zeros(4, dtype=bool))) == 0


# --- Fusion and duplicates ----------------------------------------------------------------


def ranked(*ids):
    return Ranked(np.array(ids, dtype=np.int64), np.ones(len(ids), dtype=np.float32))


def test_rrf_rewards_agreement_between_lists():
    fused = reciprocal_rank_fusion([ranked(1, 2, 3), ranked(3, 1, 4)], k=60)
    assert fused.ids.tolist()[:2] == [1, 3]
    assert fused.scores[0] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_of_nothing_is_empty():
    assert len(reciprocal_rank_fusion([Ranked.empty(), Ranked.empty()])) == 0


def test_collapse_skips_near_identical_items_and_keeps_order():
    vectors = np.array([[1, 0], [0.999, 0.0447], [0, 1], [0.6, 0.8]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    kept = DuplicateFilter(vectors, threshold=0.95).apply(ranked(0, 1, 2, 3), limit=3)
    assert kept.ids.tolist() == [0, 2, 3]


def test_collapse_respects_limit_and_empty_input():
    vectors = np.eye(4, dtype=np.float32)
    assert DuplicateFilter(vectors).apply(ranked(0, 1, 2, 3), limit=2).ids.tolist() == [0, 1]
    assert len(DuplicateFilter(vectors).apply(Ranked.empty(), limit=2)) == 0


# --- Filters ------------------------------------------------------------------------------


def test_filters_build_masks(products):
    catalog_filter = CatalogFilter(products)
    assert catalog_filter.mask(Filters()) is None

    under_20 = catalog_filter.mask(Filters(max_price=20))
    assert {p.id for p, ok in zip(products, under_20, strict=True) if ok} == {"K4", "B2", "B3", "S1"}

    over_50 = catalog_filter.mask(Filters(min_price=50))
    assert {p.id for p, ok in zip(products, over_50, strict=True) if ok} == {"K3", "W2"}

    girls = catalog_filter.mask(Filters(audiences=frozenset({Audience.GIRLS})))
    assert {p.id for p, ok in zip(products, girls, strict=True) if ok} == {"K3"}


def test_products_without_price_never_pass_a_price_filter(products):
    mask = CatalogFilter(products).mask(Filters(max_price=1_000_000))
    assert not mask[[p.id for p in products].index("N1")]
