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
        rarity setting and, in reverse lookups, by how well its wording fits the description.
        Comparable within one call, not across languages or settings.
    :ivar sense: The sense that matched best.
    """

    term: str
    score: float
    sense: Sense


@dataclass(frozen=True)
class Entry:
    """
    A term's dictionary entry.

    :ivar term: The term looked up; for an inflected or variant spelling, its base form.
    :ivar query: The text as given.
    :ivar lang: Language code of the dictionary.
    :ivar senses: Meanings, in dictionary order.
    :ivar ipa: Pronunciation in IPA, if known.
    :ivar form_of: Other terms that ``query`` is an inflected or variant spelling of, e.g. ``("dog",)`` for
        "dogs", which also has an entry of its own.
    """

    term: str
    query: str
    lang: str
    senses: tuple[Sense, ...]
    ipa: str | None = None
    form_of: tuple[str, ...] = ()


@dataclass(frozen=True)
class SimilarGroup:
    """
    Terms close in meaning to one sense of a term.

    :ivar sense: The sense they are close to.
    :ivar matches: Terms by descending score.
    """

    sense: Sense
    matches: tuple[Match, ...]


@dataclass(frozen=True)
class Suggestion:
    """
    A known spelling close to a word.

    :ivar term: The suggested spelling.
    :ivar distance: Edits away from the word (insertions, deletions, substitutions, adjacent swaps).
    :ivar frequency: How common the term is (share of all words; for an inflection, that of its base word).
    """

    term: str
    distance: int
    frequency: float


@dataclass(frozen=True)
class Result:
    """
    Outcome of a lookup. One type for every mode; fields belonging to other modes stay empty.

    :ivar mode: Which lookup produced this result.
    :ivar matches: ``"reverse"``: terms by descending score.
    :ivar entry: ``"define"``: the term's dictionary entry.
    :ivar similar: ``"define"``: terms similar to each of its senses.
    :ivar word: ``"spell"``: the word checked.
    :ivar suggestions: ``"spell"``: known spellings, closest first.
    """

    mode: Literal["reverse", "define", "spell"]
    matches: tuple[Match, ...] = ()
    entry: Entry | None = None
    similar: tuple[SimilarGroup, ...] = ()
    word: str | None = None
    suggestions: tuple[Suggestion, ...] = ()
