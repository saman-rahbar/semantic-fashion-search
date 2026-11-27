import pytest

from fashion_search.catalog import (
    build_catalog,
    document_text,
    infer_audience,
    load_products,
    product_from_record,
    read_records,
    save_products,
)
from fashion_search.models import Audience


def test_reads_gzipped_and_plain_jsonl(raw_dump, tmp_path):
    gz_rows = list(read_records(raw_dump))
    plain = tmp_path / "plain.jsonl"
    plain.write_text("\n".join(__import__("json").dumps(r) for r in gz_rows) + "\n\n")
    assert len(gz_rows) == 6
    assert list(read_records(plain)) == gz_rows


def test_catalog_keeps_priced_titled_listings_and_collapses_duplicate_titles(raw_dump):
    catalog = build_catalog(read_records(raw_dump))
    ids = {p.id for p in catalog}
    # R1 and R2 share a title: the more reviewed R2 wins. R3 has a placeholder price,
    # R4 has no title, R5 has no price.
    assert ids == {"R2", "R6"}


def test_all_scope_keeps_unpriced_listings(raw_dump):
    ids = {p.id for p in build_catalog(read_records(raw_dump), require_price=False)}
    assert ids == {"R2", "R3", "R5", "R6"}


def test_product_fields_are_cleaned():
    product = product_from_record(
        {
            "parent_asin": "X",
            "title": "  Girls   Raincoat ",
            "price": 0.5,
            "rating_number": None,
            "features": ["  Hooded ", "", "Machine wash"],
            "details": {"Department": "girls"},
            "images": [{"variant": "PT01", "large": "b.jpg"}, {"variant": "MAIN", "large": "a.jpg"}],
        }
    )
    assert product is not None
    assert product.title == "Girls Raincoat"
    assert product.price is None
    assert product.rating_count == 0
    assert product.features == ("Hooded", "Machine wash")
    assert product.image_url == "a.jpg"
    assert product.audience is Audience.GIRLS
    assert product.department == "girls"


def test_record_without_title_is_rejected():
    assert product_from_record({"parent_asin": "X", "title": None}) is None


@pytest.mark.parametrize(
    ("title", "department", "expected"),
    [
        ("Anything", "Women's", Audience.WOMEN),
        ("Anything", "unisex-child", Audience.KIDS),
        ("Anything", "baby-boys", Audience.BABY),
        ("Anything", "Unisex-Adult", Audience.UNISEX),
        ("Toddler Girls Raincoat", None, Audience.GIRLS),
        ("Kids Rain Boots", None, Audience.KIDS),
        ("Infant Sun Hat", None, Audience.BABY),
        ("Hoop Earrings for Women Girls", None, Audience.WOMEN),
        ("Couples Matching Shirts Men Women", None, Audience.UNISEX),
        ("Men's Oxford Shirt", None, Audience.MEN),
        ("Floral Maxi Dress", None, Audience.UNKNOWN),
        ("Anything", "女士", Audience.UNKNOWN),
    ],
)
def test_audience_inference(title, department, expected):
    assert infer_audience(title, department) is expected


def test_document_text_puts_title_first(products):
    product = products[0]
    assert document_text(product).startswith(product.title)


def test_save_and_load_round_trip(products, tmp_path):
    path = tmp_path / "products.jsonl"
    save_products(products, path)
    assert load_products(path) == products
