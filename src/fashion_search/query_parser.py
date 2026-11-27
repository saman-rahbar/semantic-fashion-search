"""Read hard constraints out of a shopper's sentence.

The parser finds the parts of a query that a ranking model should not have to guess:
a budget ("under $40") and who the item is for ("a 6-year-old", "my wife"). It turns
them into ``Filters`` and removes or rewrites those phrases, so the text passed on to
retrieval describes only the product.

Audience is read along two independent axes:

* life stage (baby, toddler, child, adult) restricts results to that stage;
* gender only excludes the other gender, because most adult listings never state one.

Cues are deliberately conservative. A missed constraint costs a little ranking quality;
a wrong one silently hides every correct product.
"""

from __future__ import annotations

import re
from typing import Protocol

from fashion_search.domain import CHILD_AUDIENCES, Audience, Filters, ParsedQuery


class QueryParser(Protocol):
    def parse(self, query: str) -> ParsedQuery: ...


class PassthroughParser:
    """Uses the query exactly as typed. This is what a plain keyword engine does."""

    def parse(self, query: str) -> ParsedQuery:
        return ParsedQuery(raw=query, text=query.strip())


class RuleBasedParser:
    """Deterministic constraint extraction with regular expressions.

    Chosen over an LLM call for this prototype: it adds well under a millisecond, gives
    the same answer every time, and covers every constraint type in the brief. The
    ``QueryParser`` protocol lets an LLM-backed parser replace it without other changes.
    """

    def parse(self, query: str) -> ParsedQuery:
        min_price, max_price, text = _read_price(query)
        audiences, audience_label, text = _read_audience(text)
        notes = [note for note in (_price_note(min_price, max_price), audience_label) if note]
        text = re.sub(r"\s+", " ", re.sub(r"[?!.,;:]+(?=\s|$)", " ", text)).strip()
        return ParsedQuery(
            raw=query,
            text=text or query.strip(),
            filters=Filters(min_price=min_price, max_price=max_price, audiences=audiences),
            notes=tuple(notes),
        )


# --- Budget -------------------------------------------------------------------------------

# Words after a number that mean it is not money: "under 5 years", "up to 10 lbs".
_NOT_MONEY = (
    r"years?|yrs?|yo\b|months?|mos?\b|weeks?|days?|hours?"  # ages and times
    r"|lbs?\b|pounds|kg\b|inch|in\b|cm\b|ft\b|feet|%|x\b|pack|pcs|pieces"  # weights, sizes, counts
)
_AMOUNT = rf"(\d+(?:\.\d{{1,2}})?)(?![\d.])(?!\s*-?\s*(?:{_NOT_MONEY}))"
_MONEY = rf"\$?\s*{_AMOUNT}\s*(?:dollars|bucks|usd)?"  # "$40", "40", "40 dollars"
_DOLLARS = rf"\$\s*{_AMOUNT}\s*(?:dollars|bucks|usd)?"  # needs the "$" sign
_CEILING = r"under|below|less than|cheaper than|no more than|not more than|up to|at most|max(?:imum)?"
_FLOOR = r"over|above|more than|at least|min(?:imum)?"

# Tried in order; the first match wins.
_PRICE_RULES = tuple(
    (kind, re.compile(pattern, re.I))
    for kind, pattern in (
        ("range", rf"\bbetween\s+{_MONEY}\s*(?:and|-|to)\s*{_MONEY}"),  # between $20 and $40
        ("range", rf"{_DOLLARS}\s*(?:-|to)\s*{_MONEY}"),  # $20-$40, $20 to 40
        ("max", rf"(?:\b(?:{_CEILING})|<=?)\s*{_MONEY}"),  # under $40, under 40
        ("max", rf"{_DOLLARS}\s+or\s+(?:less|under|below)"),  # $40 or less
        ("min", rf"(?:\b(?:{_FLOOR})|>=?)\s*{_DOLLARS}"),  # over $100; "women over 50" stays an age
        ("min", rf"{_DOLLARS}\s*(?:or more|and up|\+)"),  # $100 and up
        ("around", rf"\b(?:around|about|roughly)\s+{_DOLLARS}"),  # around $50, read as $40 to $60
    )
)


def _read_price(text: str) -> tuple[float | None, float | None, str]:
    """The price range a query asks for, and the query with that phrase removed."""
    for kind, pattern in _PRICE_RULES:
        match = pattern.search(text)
        if match:
            amounts = [float(group) for group in match.groups() if group is not None]
            low, high = _price_bounds(kind, amounts)
            return low, high, f"{text[: match.start()]} {text[match.end() :]}".strip()
    return None, None, text


def _price_bounds(kind: str, amounts: list[float]) -> tuple[float | None, float | None]:
    if kind == "range":
        low, high = sorted(amounts[:2])
        return low, high
    if kind == "max":
        return None, amounts[0]
    if kind == "min":
        return amounts[0], None
    return round(amounts[0] * 0.8, 2), round(amounts[0] * 1.2, 2)


def _price_note(low: float | None, high: float | None) -> str | None:
    if low is not None and high is not None:
        return f"${low:g} to ${high:g}"
    if high is not None:
        return f"under ${high:g}"
    if low is not None:
        return f"over ${low:g}"
    return None


# --- Audience -----------------------------------------------------------------------------

_AGE = re.compile(r"\b(?:aged?\s+(\d{1,2})|(\d{1,2})\s*-?\s*(?:years?|yrs?|yo)(?:\s*-?\s*olds?)?)\b", re.I)

# (words, life stage, gender). A stage restricts; a gender only excludes the other gender.
_AUDIENCE_WORDS: tuple[tuple[re.Pattern[str], str | None, str | None], ...] = (
    (re.compile(r"\b(?:babies|baby|infants?|newborns?)\b", re.I), "baby", None),
    (re.compile(r"\btoddlers?\b", re.I), "toddler", None),
    (re.compile(r"\b(?:kids?|child|children|little ones?)\b", re.I), "child", None),
    (re.compile(r"\bgirls?\b", re.I), "child", "female"),
    (re.compile(r"\bboys?\b", re.I), "child", "male"),
    (re.compile(r"\b(?:women'?s?|woman|ladies|lady|wife|girlfriend|mom|mother)\b", re.I), "adult", "female"),
    (re.compile(r"\b(?:men'?s?|guys?|husband|boyfriend|dad|father)\b", re.I), "adult", "male"),
    (re.compile(r"\b(?:daughter|niece|she|her)\b", re.I), None, "female"),
    (re.compile(r"\b(?:son|nephew|he|him)\b", re.I), None, "male"),
)

_CHILD_STAGES = ("baby", "toddler", "child")  # youngest first
_STAGE_AUDIENCES = {
    "baby": frozenset({Audience.BABY}),
    "toddler": frozenset({Audience.BABY, Audience.KIDS, Audience.GIRLS, Audience.BOYS}),
    "child": frozenset({Audience.KIDS, Audience.GIRLS, Audience.BOYS}),
    "adult": frozenset(Audience) - CHILD_AUDIENCES,
}
_GENDER_EXCLUDES = {
    "female": frozenset({Audience.MEN, Audience.BOYS}),
    "male": frozenset({Audience.WOMEN, Audience.GIRLS}),
}
_STAGE_WORDS = {"baby": "baby", "toddler": "toddler", "child": "kids"}


def _read_audience(text: str) -> tuple[frozenset[Audience] | None, str | None, str]:
    """Which audiences a query allows, a label such as "for kids", and the rewritten query."""
    age_stage, text = _read_age(text)
    word_stages, genders = _audience_words(text)
    stage = age_stage or _resolve_stage(word_stages)
    gender = genders.pop() if len(genders) == 1 else None
    if stage is None and gender is None:
        return None, None, text
    return _allowed_audiences(stage, gender), f"for {_label(stage, gender)}", text


def _read_age(text: str) -> tuple[str | None, str]:
    """'a 6-year-old' gives the stage 'child', and the phrase becomes the word 'kids'."""
    match = _AGE.search(text)
    if not match:
        return None, text
    stage = _stage_for_age(int(next(g for g in match.groups() if g is not None)))
    word = _STAGE_WORDS.get(stage or "", "")
    return stage, f"{text[: match.start()]}{word}{text[match.end() :]}"


def _stage_for_age(age: int) -> str | None:
    if age < 2:
        return "baby"
    if age < 4:
        return "toddler"
    if age < 13:
        return "child"
    if age >= 18:
        return "adult"
    return None  # teenagers wear both children's and adult sizes


def _audience_words(text: str) -> tuple[set[str], set[str]]:
    stages: set[str] = set()
    genders: set[str] = set()
    for pattern, stage, gender in _AUDIENCE_WORDS:
        if pattern.search(text):
            stages.update([stage] if stage else [])
            genders.update([gender] if gender else [])
    return stages, genders


def _resolve_stage(stages: set[str]) -> str | None:
    """One stage when the words agree; none when they mix adults and children."""
    children = [s for s in _CHILD_STAGES if s in stages]
    if children and "adult" in stages:
        return None
    if children:
        return children[0]
    return "adult" if "adult" in stages else None


def _allowed_audiences(stage: str | None, gender: str | None) -> frozenset[Audience]:
    allowed = set(_STAGE_AUDIENCES.get(stage or "", frozenset(Audience)))
    if stage not in _CHILD_STAGES:
        allowed.add(Audience.UNKNOWN)  # most adult listings never say who they are for
    if gender:
        allowed -= _GENDER_EXCLUDES[gender]
    return frozenset(allowed)


def _label(stage: str | None, gender: str | None) -> str:
    if stage == "baby":
        return "babies"
    if stage == "toddler":
        return "toddlers"
    if stage == "child":
        return {"female": "girls", "male": "boys"}.get(gender or "", "kids")
    if stage == "adult":
        return {"female": "women", "male": "men"}.get(gender or "", "adults")
    # Gender without a life stage: "my son" could be four or forty.
    return {"female": "women or girls", "male": "men or boys"}.get(gender or "", "anyone")
