"""
ABOUT: finds the definitions nearest a query vector, then score each term
by its best-matching sense plus a word-rarity term. Model-free, so it is
testable on random vectors.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from revdict.pack import Floats, Ints, Pack, truncate

SHORTLIST = 5_000  # definitions the prefix stage passes on; 2k lost 1.3 pts acc@10 vs exhaustive, 5k 0.3 (CLAUDE.md)
SAMPLE_STRIDE = 16  # every n-th prefix score estimates the shortlist cut-off, so only ~2x SHORTLIST are selected from
RARITY_SCALE = 0.2  # score shift for the rarest words at rarity = ±1; close candidates differ by ~0.01-0.05 cosine
ZIPF_MAX = 8.0  # wordfreq's Zipf scale (log10 of uses per billion words) tops out near 8 for the commonest words


def rareness(frequencies: npt.ArrayLike) -> Floats:
    """
    Map word frequencies to how rare each word is, linearly in log-frequency.

    :param frequencies: wordfreq frequencies (share of all words, 0-1).
    :returns: 0 for the commonest words … 1 for words used about once per billion words or less.
    """
    zipf = np.log10(np.maximum(np.asarray(frequencies, np.float64), 1e-9)) + 9
    return np.clip(1 - zipf / ZIPF_MAX, 0, 1).astype(np.float32)


@dataclass(frozen=True)
class Hit:
    """One ranked term: its index, the index of its best-matching definition, and its score."""

    term: int
    definition: int
    score: float


class Index:
    """
    Search structures of one open pack. Holds the float prefix (~130 MB for English) and sense mappings in memory;
    full vectors stay memory-mapped and only shortlisted rows are read.
    """

    def __init__(self, pack: Pack) -> None:
        """
        :param pack: Open pack; it must stay open while the index is used.
        """
        self._vectors = pack.vectors
        self._prefix_dims = pack.manifest.prefix_dims
        # re-normalised after float16 storage, so scores at dims <= prefix length are exact cosines
        self._prefixes = {self._prefix_dims: truncate(np.asarray(pack.prefix, np.float32), self._prefix_dims)}
        senses = pack.sense_index()
        senses = senses[np.argsort(senses[:, 0], kind="stable")]  # grouped by definition
        self._owners = senses[:, 1]  # terms using each definition, definition by definition
        self._owner_starts = np.searchsorted(senses[:, 0], np.arange(len(self._vectors) + 1))
        self._rareness = rareness(pack.frequencies())

    def search(self, query: Floats, *, dims: int, rarity: float, limit: int, min_score: float | None) -> list[Hit]:
        """
        Two-stage search: shortlist definitions on the prefix, re-rank them at ``dims``, then keep each term's best.

        :param query: Full-length unit query vector.
        :param dims: Vector length to compare at; at or below the prefix length, the prefix stage is final.
        :param rarity: -1 favours common words … 0 off … +1 favours rare words.
        :param limit: Maximum number of terms returned.
        :param min_score: Drop terms scoring below this, if given.
        :returns: Terms by descending score (ties by term index).
        """
        first = min(dims, self._prefix_dims)
        prefix_scores = self._prefix(first) @ truncate(query, first)
        shortlist = np.sort(_top(prefix_scores, SHORTLIST))  # sorted rows read the memory map sequentially
        if dims > first:
            rows = np.asarray(self._vectors[shortlist, :dims], np.float32)
            norms = np.sqrt(np.einsum("ij,ij->i", rows, rows))  # cosine without a normalised copy of the rows
            similarity: Floats = ((rows @ truncate(query, dims)) / np.where(norms == 0, 1, norms)).astype(np.float32)
        else:
            similarity = prefix_scores[shortlist]

        starts = self._owner_starts[shortlist]
        counts = self._owner_starts[shortlist + 1] - starts
        if not counts.sum():
            return []
        owners = self._owners[_ranges(starts, counts)]  # one entry per (definition, term using it)
        definitions = np.repeat(shortlist, counts)
        scores = np.repeat(similarity, counts) + rarity * RARITY_SCALE * self._rareness[owners]

        by_term = np.lexsort((-scores, owners))  # each term's best sense first
        best = by_term[np.r_[True, owners[by_term][1:] != owners[by_term][:-1]]]
        ranked = best[np.argsort(-scores[best], kind="stable")]
        if min_score is not None:
            ranked = ranked[scores[ranked] >= min_score]
        return [Hit(int(owners[i]), int(definitions[i]), float(scores[i])) for i in ranked[:limit]]

    def _prefix(self, dims: int) -> Floats:
        if dims not in self._prefixes:
            self._prefixes[dims] = truncate(self._prefixes[self._prefix_dims], dims)
        return self._prefixes[dims]


def _top(scores: Floats, k: int) -> Ints:
    """
    Indices of the ``k`` highest scores, unordered; exact, ~5x faster than a full selection on large inputs.

    A cut-off taken from a strided sample keeps ~2k candidates. If at least ``k`` scores clear it, the true top
    ``k`` all do, so selecting among the candidates is exact; otherwise it falls back to selecting from all.
    """
    if k >= len(scores):
        return np.arange(len(scores))
    sample = scores[::SAMPLE_STRIDE]
    rank = 2 * k // SAMPLE_STRIDE  # the sample's rank-th highest score is the cut-off
    if 0 < rank < len(sample):
        cutoff = np.partition(sample, len(sample) - rank)[len(sample) - rank]
        candidates = np.flatnonzero(scores >= cutoff)
        if len(candidates) >= k:
            return candidates[np.argpartition(scores[candidates], len(candidates) - k)[len(candidates) - k :]]
    return np.argpartition(scores, len(scores) - k)[len(scores) - k :]


def _ranges(starts: Ints, counts: Ints) -> Ints:
    """Concatenation of ``range(start, start + count)`` for each pair, vectorised."""
    offsets = np.cumsum(counts) - counts
    return np.repeat(starts - offsets, counts) + np.arange(counts.sum())
