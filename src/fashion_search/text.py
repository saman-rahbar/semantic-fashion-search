"""Split text into comparable words, so "Women's Jackets" and "womens jacket" match.

Shared by the keyword index, keyword queries and the "matched words" explanation.
"""

from __future__ import annotations

import re
from functools import lru_cache

import snowballstemmer

_STEMMER = snowballstemmer.stemmer("english")
_WORD = re.compile(r"[a-z0-9]+")

# Spellings that a shopper and a seller write differently but mean the same thing.
_NORMALISE = (
    (re.compile(r"\bt[\s-]?shirts?\b|\btee[\s-]shirts?\b"), "tshirt"),
    (re.compile(r"\bflip[\s-]flops?\b"), "flipflop"),
    (re.compile(r"\bcover[\s-]ups?\b"), "coverup"),
    (re.compile(r"\b(\w+)'s\b"), r"\1"),
)

STOPWORDS = frozenset(
    """
    a about above after again all also am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further get go going had has have having he her here hers herself him himself his
    how i if in into is it its itself just like looking me more most my myself need no nor
    not now of off on once only or other our ours out over own please really same she
    should so some something such than that the their theirs them then there these they
    this those through to too under until up very want was we were what when where which
    while who whom why will with would you your yours
    """.split()
)


@lru_cache(maxsize=262_144)
def stem(word: str) -> str:
    return str(_STEMMER.stemWord(word))


def normalise(text: str) -> str:
    text = text.lower()
    for pattern, replacement in _NORMALISE:
        text = pattern.sub(replacement, text)
    return text


def words(text: str) -> list[str]:
    """Lower-cased content words, before stemming."""
    return [w for w in _WORD.findall(normalise(text)) if w not in STOPWORDS]


def tokenize(text: str) -> list[str]:
    """Stemmed content words. ``"Women's Rain Jackets"`` becomes ``["women", "rain", "jacket"]``."""
    return [stem(w) for w in words(text)]
