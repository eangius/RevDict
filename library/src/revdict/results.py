"""
ABOUT: immutable data-types returned by the library
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Sense:
    """
    One meaning of a term, as defined in the dictionary.

    :ivar definition: Definition text (English, for every language).
    :ivar pos: Part of speech, e.g. ``"noun"``.
    :ivar tags: Usage labels, e.g. ``("archaic",)``.
    """

    definition: str
    pos: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Match:
    """
    A term found for a query.

    :ivar term: The word or phrase.
    :ivar score: Relevance; higher is better. Cosine similarity of the best-matching sense, shifted by the
        rarity setting. Comparable within one call, not across languages or settings.
    :ivar sense: The sense that matched best.
    """

    term: str
    score: float
    sense: Sense


@dataclass(frozen=True)
class Result:
    """
    Outcome of a lookup. One type for every mode; fields belonging to other modes stay empty.

    :ivar matches: Terms by descending score.
    :ivar mode: Which lookup produced this result; only ``"reverse"`` exists so far.
    """

    matches: tuple[Match, ...]
    mode: Literal["reverse"] = "reverse"
