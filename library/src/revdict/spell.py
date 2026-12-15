"""
ABOUT: Spelling suggestions: known words within a few edits of a misspelling, closest then most common first.
Model-free numpy: the word list is bucketed by length into character matrices, and the edit distance is computed
for a whole bucket at once, so no per-word Python loop runs at query time.
"""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

Codes = npt.NDArray[np.uint32]  # one row of Unicode code points per word


class Speller:
    """
    Suggests known spellings for a word: edit distance with adjacent swaps counting as one edit ("teh" → "the"),
    case-insensitive, ties broken by frequency ("tommorow" → "tomorrow" before "tommyrot").
    Holds about 4 bytes per character of the word list (~15 MB for English).
    """

    def __init__(self, words: Sequence[str], frequencies: Sequence[float], terms: Sequence[bool] | None = None) -> None:
        """
        :param words: Known spellings.
        :param frequencies: Frequency of each word, row-aligned with ``words``.
        :param terms: Whether each word is a term itself rather than an inflection or variant (whose frequency may
            be its base word's); terms win ties. ``None`` means all are terms.
        """
        best: dict[str, tuple[bool, bool, float, str]] = {}  # lowercase -> preferred spelling: term, lowercase, freq
        for word, frequency, term in zip(words, frequencies, terms or [True] * len(words), strict=True):
            candidate = (term, word == word.lower(), frequency, word)  # "weird" over its variant "WEIRD"
            if candidate > best.get(word.lower(), (False, False, -1.0, "")):
                best[word.lower()] = candidate
        by_length: dict[int, list[str]] = defaultdict(list)
        for key in best:
            by_length[len(key)].append(key)
        self._buckets: dict[int, tuple[Codes, list[tuple[bool, bool, float, str]]]] = {}
        for length, keys in by_length.items():
            if length:
                codes = np.array(keys, dtype=f"<U{length}").view(np.uint32).reshape(len(keys), length)
                self._buckets[length] = (codes, [best[key] for key in keys])

    def suggest(self, word: str, max_distance: int, limit: int) -> list[tuple[str, int, float]]:
        """
        :param word: Word to check.
        :param max_distance: Largest edit distance suggested.
        :param limit: Maximum number of suggestions.
        :returns: ``(spelling, distance, frequency)``, by distance, then spellings cased like ``word`` (a lowercase
            word suggests common words before names), then descending frequency, then terms before the
            inflections or variants sharing their frequency, then spelling.
        """
        lowered = word.lower()
        query = np.array([lowered], dtype=f"<U{max(len(lowered), 1)}").view(np.uint32)[: len(lowered)]
        found: list[tuple[int, bool, float, bool, str]] = []  # distance, case differs, frequency, is term, text
        for length in range(max(1, len(query) - max_distance), len(query) + max_distance + 1):
            if length in self._buckets:
                codes, kept = self._buckets[length]
                rows, distances = _distances(query, codes, max_distance)
                for row, distance in zip(rows.tolist(), distances.tolist(), strict=True):
                    term, lowercase, frequency, spelling = kept[row]
                    found.append((distance, lowercase != (word == lowered), frequency, term, spelling))
        found.sort(key=lambda s: (s[0], s[1], -s[2], not s[3], s[4]))
        return [(spelling, distance, frequency) for distance, _, frequency, _, spelling in found[:limit]]


def _distances(query: Codes, words: Codes, max_distance: int) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.int32]]:
    """
    Optimal-string-alignment distance from ``query`` to every row of ``words`` (all of one length), computed
    row-of-the-table at a time for all words together; words already beyond ``max_distance`` are dropped early.

    :returns: Indices of the words within ``max_distance``, and their distances.
    """
    count, length = words.shape
    steps = np.arange(length + 1, dtype=np.int32)
    alive = np.arange(count)
    before, previous = None, np.broadcast_to(steps, (count, length + 1))  # distances from query[:i-2], query[:i-1]
    for i, char in enumerate(query, start=1):
        rows = words[alive]
        best = np.minimum(previous[:, :-1] + (rows != char), previous[:, 1:] + 1)  # substitute, delete
        if before is not None and length > 1:
            swapped = (rows[:, :-1] == char) & (rows[:, 1:] == query[i - 2])
            best[:, 1:] = np.where(swapped, np.minimum(best[:, 1:], before[:, :-2] + 1), best[:, 1:])
        start = np.full((len(alive), 1), i, np.int32)
        current = np.minimum.accumulate(np.hstack([start, best]) - steps, axis=1) + steps  # then insert
        keep = current.min(axis=1) <= max_distance
        alive, before, previous = alive[keep], previous[keep], current[keep]
        if not len(alive):
            break
    within = previous[:, -1] <= max_distance
    return alive[within], previous[within, -1]
