"""
ABOUT: finds the definitions nearest a query vector, then scores each term by its best-matching sense plus a
word-rarity term and, for the leading terms, an optional boost. Model-free, so it is testable on random vectors.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from revdict.pack import Floats, Ints, Pack, truncate
from revdict.wording import Boost

SHORTLIST = 5_000  # definitions re-ranked (~10 MB scratch at 512 dims); 2k lost 1.3 pts acc@10 vs exhaustive, 5k 0.3
BOOSTED = 300  # leading terms a boost re-ranks (more if the limit is higher): it reads text, so not the whole shortlist
PREFIX_CHUNK = 32_768  # prefix rows widened to float32 at a time: ~8 MB scratch instead of a 2x float32 copy
QUERY_BATCH = 16  # queries sharing one pass over the prefix: (queries x definitions) float32 scores, ~33 MB for English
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
    Search structures of one open pack. Holds sense mappings and per-row prefix norms in memory; the float16 prefix
    and the full vectors stay memory-mapped, and only shortlisted full rows are read.
    """

    def __init__(self, pack: Pack) -> None:
        """
        :param pack: Open pack; it must stay open while the index is used.
        """
        self._vectors = pack.vectors
        self._prefix = pack.prefix
        self._prefix_dims = pack.manifest.prefix_dims
        self._inverse_norms: dict[int, Floats] = {}  # by dims: scores at dims <= prefix length are exact cosines
        senses = pack.sense_index()
        senses = senses[np.argsort(senses[:, 0], kind="stable")]  # grouped by definition
        self._owners = senses[:, 1]  # terms using each definition, definition by definition
        self._owner_starts = np.searchsorted(senses[:, 0], np.arange(len(self._vectors) + 1))
        self._rareness = rareness(pack.frequencies())

    def search(
        self,
        query: Floats,
        *,
        dims: int,
        rarity: float,
        limit: int,
        min_score: float | None,
        boost: Boost | None = None,
    ) -> list[Hit]:
        """
        Two-stage search: shortlist definitions on the prefix, re-rank them at ``dims``, then keep each term's best.

        :param query: Full-length unit query vector.
        :param dims: Vector length to compare at; at or below the prefix length, the prefix stage is final.
        :param rarity: -1 favours common words … 0 off … +1 favours rare words.
        :param limit: Maximum number of terms returned.
        :param min_score: Drop terms scoring below this, if given.
        :param boost: Adds to the score of each sense of the :data:`BOOSTED` leading terms, which are then re-ranked.
        :returns: Terms by descending score (ties by term index).
        """
        return self.search_many(query[None], dims=dims, rarity=rarity, limit=limit, min_score=min_score, boost=boost)[0]

    def search_many(
        self,
        queries: Floats,
        *,
        dims: int,
        rarity: float,
        limit: int,
        min_score: float | None,
        boost: Boost | None = None,
    ) -> list[list[Hit]]:
        """
        :meth:`search` for several queries, sharing each pass over the prefix (the memory-bound part) between
        up to :data:`QUERY_BATCH` of them.

        :param queries: Unit query vectors, one per row.
        :returns: One result list per query, row-aligned with ``queries``.
        """
        first = min(dims, self._prefix_dims)
        results = []
        for start in range(0, len(queries), QUERY_BATCH):
            batch = queries[start : start + QUERY_BATCH]
            for query, prefix_scores in zip(batch, self._prefix_scores(truncate(batch, first)), strict=True):
                results.append(self._rank(query, prefix_scores, dims, rarity, limit, min_score, boost))
        return results

    def _rank(
        self,
        query: Floats,
        prefix_scores: Floats,
        dims: int,
        rarity: float,
        limit: int,
        min_score: float | None,
        boost: Boost | None,
    ) -> list[Hit]:
        shortlist = np.sort(_top(prefix_scores, SHORTLIST))  # sorted rows read the memory map sequentially
        if dims > self._prefix_dims:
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

        ranked = _best_senses(owners, scores)
        if boost is not None:
            leading = np.isin(owners, owners[ranked[: max(limit, BOOSTED)]])  # all their senses: the best may change
            owners, definitions = owners[leading], definitions[leading]
            scores = scores[leading] + boost(owners, definitions)
            ranked = _best_senses(owners, scores)
        if min_score is not None:
            ranked = ranked[scores[ranked] >= min_score]
        return [Hit(int(owners[i]), int(definitions[i]), float(scores[i])) for i in ranked[:limit]]

    def _prefix_scores(self, queries: Floats) -> Floats:
        """Cosine of each query row with every prefix row cut to the queries' length, as ``(queries, rows)``."""
        dims = queries.shape[1]
        if dims not in self._inverse_norms:
            norms = self._chunked(lambda rows: np.sqrt(np.einsum("ij,ij->i", rows, rows))[None], dims, 1)[0]
            self._inverse_norms[dims] = (1 / np.where(norms == 0, 1, norms)).astype(np.float32)
        return self._chunked(lambda rows: queries @ rows.T, dims, len(queries)) * self._inverse_norms[dims]

    def _chunked(self, column_wise: Callable[[Floats], Floats], dims: int, height: int) -> Floats:
        """
        Apply ``column_wise`` to the prefix, widening float16 rows to float32 a chunk at a time; its output has one
        column per prefix row, so each query's scores stay contiguous for the top-k selection.
        """
        out = np.empty((height, len(self._prefix)), np.float32)
        scratch = np.empty((min(PREFIX_CHUNK, len(self._prefix)), dims), np.float32)
        for start in range(0, len(self._prefix), PREFIX_CHUNK):
            rows = scratch[: min(PREFIX_CHUNK, len(self._prefix) - start)]
            rows[...] = self._prefix[start : start + len(rows), :dims]
            out[:, start : start + len(rows)] = column_wise(rows)
        return out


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


def _best_senses(owners: Ints, scores: Floats) -> Ints:
    """Positions of each term's highest-scoring sense, by descending score (ties by term index)."""
    by_term = np.lexsort((-scores, owners))
    best = by_term[np.r_[True, owners[by_term][1:] != owners[by_term][:-1]]]
    return best[np.argsort(-scores[best], kind="stable")]


def _ranges(starts: Ints, counts: Ints) -> Ints:
    """Concatenation of ``range(start, start + count)`` for each pair, vectorised."""
    offsets = np.cumsum(counts) - counts
    return np.repeat(starts - offsets, counts) + np.arange(counts.sum())
