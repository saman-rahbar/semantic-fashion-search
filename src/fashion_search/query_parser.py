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

from fashion_search.models import CHILD_AUDIENCES, Audience, Filters, ParsedQuery


class QueryParser(Protocol):
    def parse(self, query: str) -> ParsedQuery: ...


class PassthroughParser:
    """Uses the query exactly as typed. This is what a plain keyword engine does."""

    def parse(self, query: str) -> ParsedQuery:
        return ParsedQuery(raw=query, text=query.strip())


# A money amount. The look-aheads stop "under 5 years" or "up to 10 lbs" reading as prices.
_AMOUNT = (
    r"(\d+(?:\.\d{1,2})?)(?![\d.])"
    r"(?!\s*-?\s*(?:years?|yrs?|yo\b|months?|mos?\b|weeks?|days?|hours?|lbs?\b|pounds|kg\b|"
    r"inch|in\b|cm\b|ft\b|feet|%|x\b|pack|pcs|pieces))"
)
_MONEY = rf"\$?\s*{_AMOUNT}\s*(?:dollars|bucks|usd)?"
_DOLLARS = rf"\$\s*{_AMOUNT}\s*(?:dollars|bucks|usd)?"

_PRICE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(rf"\bbetween\s+{_MONEY}\s*(?:and|-|to)\s*{_MONEY}", re.I), "range"),
    (re.compile(rf"{_DOLLARS}\s*(?:-|to)\s*{_MONEY}", re.I), "range"),
    (
        re.compile(
            rf"(?:\b(?:under|below|less than|cheaper than|no more than|not more than|up to|"
            rf"at most|max(?:imum)?)|<=?)\s*{_MONEY}",
            re.I,
        ),
        "max",
    ),
    (re.compile(rf"{_DOLLARS}\s+or\s+(?:less|under|below)", re.I), "max"),
    (
        re.compile(rf"(?:\b(?:over|above|more than|at least|min(?:imum)?)|>=?)\s*{_DOLLARS}", re.I),
        "min",
    ),
    (re.compile(rf"{_DOLLARS}\s*(?:or more|and up|\+)", re.I), "min"),
    (re.compile(rf"\b(?:around|about|roughly)\s+{_DOLLARS}", re.I), "around"),
)

_AGE = re.compile(
    r"\b(?:aged?\s+(\d{1,2})|(\d{1,2})\s*-?\s*(?:years?|yrs?|yo)(?:\s*-?\s*olds?)?)\b",
    re.I,
)

# (pattern, stage, gender). Stage restricts; gender only excludes the other gender.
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

_CHILD_STAGES = ("baby", "toddler", "child")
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


class RuleBasedParser:
    """Deterministic constraint extraction with regular expressions.

    Chosen over an LLM call for this prototype: it adds well under a millisecond, gives
    the same answer every time, and covers every constraint type in the brief. The
    ``QueryParser`` protocol lets an LLM-backed parser replace it without other changes.
    """

    def parse(self, query: str) -> ParsedQuery:
        min_price, max_price, text = self._price(query)
        audiences, label, text = self._audience(text)

        notes: list[str] = []
        if min_price is not None and max_price is not None:
            notes.append(f"${min_price:g} to ${max_price:g}")
        elif max_price is not None:
            notes.append(f"under ${max_price:g}")
        elif min_price is not None:
            notes.append(f"over ${min_price:g}")
        if label:
            notes.append(f"for {label}")

        text = re.sub(r"\s+", " ", re.sub(r"[?!.,;:]+(?=\s|$)", " ", text)).strip()
        return ParsedQuery(
            raw=query,
            text=text or query.strip(),
            filters=Filters(min_price=min_price, max_price=max_price, audiences=audiences),
            notes=tuple(notes),
        )

    @staticmethod
    def _price(text: str) -> tuple[float | None, float | None, str]:
        for pattern, kind in _PRICE_RULES:
            match = pattern.search(text)
            if not match:
                continue
            numbers = [float(g) for g in match.groups() if g is not None]
            remaining = f"{text[: match.start()]} {text[match.end() :]}".strip()
            if kind == "range":
                low, high = sorted(numbers[:2])
                return low, high, remaining
            if kind == "max":
                return None, numbers[0], remaining
            if kind == "min":
                return numbers[0], None, remaining
            return round(numbers[0] * 0.8, 2), round(numbers[0] * 1.2, 2), remaining
        return None, None, text

    @staticmethod
    def _audience(text: str) -> tuple[frozenset[Audience] | None, str | None, str]:
        age_stage: str | None = None
        age_match = _AGE.search(text)
        if age_match:
            age = int(next(g for g in age_match.groups() if g is not None))
            age_stage = "baby" if age < 2 else "toddler" if age < 4 else "child" if age < 13 else None
            if age >= 18:
                age_stage = "adult"
            word = _STAGE_WORDS.get(age_stage or "", "")
            text = f"{text[: age_match.start()]}{word}{text[age_match.end() :]}"

        word_stages: set[str] = set()
        genders: set[str] = set()
        for pattern, stage, gender in _AUDIENCE_WORDS:
            if pattern.search(text):
                if stage:
                    word_stages.add(stage)
                if gender:
                    genders.add(gender)

        stage = age_stage or _resolve_stage(word_stages)
        gender = genders.pop() if len(genders) == 1 else None
        if stage is None and gender is None:
            return None, None, text

        allowed = set(_STAGE_AUDIENCES.get(stage or "", frozenset(Audience)))
        if stage not in _CHILD_STAGES:
            allowed.add(Audience.UNKNOWN)
        if gender:
            allowed -= _GENDER_EXCLUDES[gender]
        return frozenset(allowed), _label(stage, gender), text


def _resolve_stage(stages: set[str]) -> str | None:
    """One stage when the words agree; none when they mix adults and children."""
    children = [s for s in _CHILD_STAGES if s in stages]
    if children and "adult" in stages:
        return None
    if children:
        return children[0]
    return "adult" if "adult" in stages else None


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
