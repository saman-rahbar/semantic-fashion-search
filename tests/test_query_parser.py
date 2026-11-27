import pytest

from fashion_search.domain import Audience
from fashion_search.query_parser import PassthroughParser, RuleBasedParser

A = Audience
CHILD = {A.KIDS, A.GIRLS, A.BOYS}


@pytest.fixture
def parse():
    return RuleBasedParser().parse


def test_brief_query_with_age_and_budget(parse):
    q = parse("Rain jacket for a 6-year-old under $40")
    assert q.filters.max_price == 40
    assert q.filters.min_price is None
    assert q.filters.audiences == CHILD
    assert q.text == "Rain jacket for a kids"
    assert q.notes == ("under $40", "for kids")


@pytest.mark.parametrize(
    "query",
    ["I need an outfit to go to the beach this summer", "What should I wear to a fall wedding as a guest?"],
)
def test_brief_queries_without_constraints_pass_through(parse, query):
    q = parse(query)
    assert q.filters.is_empty
    assert "?" not in q.text


@pytest.mark.parametrize(
    ("query", "low", "high"),
    [
        ("dress shirt between $20 and $40", 20, 40),
        ("dress shirt between 40 and 20 dollars", 20, 40),
        ("boots $50-$80", 50, 80),
        ("boots $50 to 80", 50, 80),
        ("socks under 15", None, 15),
        ("socks less than $15.50", None, 15.5),
        ("socks $15 or less", None, 15),
        ("watch over $100", 100, None),
        ("watch $100 and up", 100, None),
        ("bag around $50", 40, 60),
    ],
)
def test_price_phrases(parse, query, low, high):
    q = parse(query)
    assert (q.filters.min_price, q.filters.max_price) == (low, high)


@pytest.mark.parametrize("query", ["pajamas for kids under 5 years", "jacket up to 10 lbs", "dress for women over 50"])
def test_numbers_that_are_not_prices_are_left_alone(parse, query):
    q = parse(query)
    assert q.filters.max_price is None and q.filters.min_price is None


@pytest.mark.parametrize(
    ("query", "expected", "label"),
    [
        ("swimsuit for a 10 year old girl", {A.KIDS, A.GIRLS}, "girls"),
        ("pajamas for a 1 year old", {A.BABY}, "babies"),
        ("winter boots for a toddler", {A.BABY, A.KIDS, A.GIRLS, A.BOYS}, "toddlers"),
        ("gift for my dad", {A.MEN, A.UNISEX, A.UNKNOWN}, "men"),
        ("women's hiking boots", {A.WOMEN, A.UNISEX, A.UNKNOWN}, "women"),
        ("gloves for my son", set(Audience) - {A.WOMEN, A.GIRLS}, "men or boys"),
        ("matching pajamas for mom and her baby", set(Audience) - {A.MEN, A.BOYS}, "women or girls"),
    ],
)
def test_audience_phrases(parse, query, expected, label):
    q = parse(query)
    assert q.filters.audiences == frozenset(expected)
    assert f"for {label}" in q.notes


def test_age_wins_over_adult_words(parse):
    assert parse("raincoat for my 7 year old, like the women's one").filters.audiences == {A.KIDS, A.GIRLS}


def test_spider_man_does_not_make_a_kids_query_adult(parse):
    assert parse("spider-man pajamas for kids").filters.audiences == CHILD


def test_query_made_only_of_constraints_keeps_some_text(parse):
    assert parse("under $20").text == "under $20"


def test_passthrough_parser_changes_nothing():
    q = PassthroughParser().parse("  Rain jacket under $40 ")
    assert q.text == "Rain jacket under $40"
    assert q.filters.is_empty
