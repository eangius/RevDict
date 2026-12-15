import itertools
from pathlib import Path

import numpy as np
import pytest

from revdict.embed import MODEL_DIMS
from revdict.engine import ALLOWED_DIMS
from revdict.pack import Pack, truncate
from revdict.search import RARITY_SCALE, Index, _top, rareness


# Two-stage search returns every term with its best-sense score (+ rarity), in score order, as brute force does.
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("dims", ALLOWED_DIMS)
@pytest.mark.parametrize("rarity", [-1.0, 0.0, 0.5])
def test__two_stage_search_matches_brute_force(tmp_path: Path, write_random_pack, seed, dims, rarity) -> None:
    lexicon, vectors = write_random_pack(tmp_path, seed=seed)
    query = truncate(vectors[seed] + np.random.default_rng(seed).normal(0, 0.05, MODEL_DIMS), MODEL_DIMS)

    with Pack(tmp_path) as pack:
        hits = Index(pack).search(query, dims=dims, rarity=rarity, limit=len(lexicon.terms), min_score=None)
        stored = pack.prefix if dims <= pack.manifest.prefix_dims else pack.vectors
        similarity = truncate(np.asarray(stored, np.float32), dims) @ truncate(query, dims)

    bonus = rarity * RARITY_SCALE * rareness([term.frequency for term in lexicon.terms])
    expected: dict[int, float] = {}
    for sense in lexicon.senses:  # each term scores by its best sense
        score = similarity[sense.definition] + bonus[sense.term]
        expected[sense.term] = max(expected.get(sense.term, -np.inf), score)

    assert sorted(hit.term for hit in hits) == sorted(expected)
    assert np.allclose([hit.score for hit in hits], [expected[hit.term] for hit in hits], atol=1e-5)
    assert all(a.score >= b.score for a, b in itertools.pairwise(hits))


# Rarity decides between equally similar terms; min_score drops weak matches.
def test__rarity_reorders_terms_sharing_a_definition(tmp_path: Path, write_random_pack) -> None:
    lexicon, vectors = write_random_pack(tmp_path, terms=2, definitions=1)  # both terms use the only definition
    common, rare = sorted(range(2), key=lambda i: -lexicon.terms[i].frequency)

    with Pack(tmp_path) as pack:
        index = Index(pack)
        first = {r: index.search(vectors[0], dims=512, rarity=r, limit=2, min_score=None)[0].term for r in (-1, 1)}
        assert len(index.search(vectors[0], dims=512, rarity=0, limit=2, min_score=0.99)) == 2
        assert index.search(vectors[0], dims=512, rarity=0, limit=2, min_score=1.01) == []

    assert first == {-1: common, 1: rare}


# Top-k selection is exact, including when the sampled cut-off misses and it falls back to a full selection.
@pytest.mark.parametrize("seed", range(5))
def test__top_k_selection_is_exact(seed: int) -> None:
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=100_000).astype(np.float32)
    k = int(rng.integers(1, 10_000))
    expected = set(np.argsort(-scores, kind="stable")[:k].tolist())
    assert set(_top(scores, k).tolist()) == expected

    skewed = scores.copy()
    skewed[::16] = 10  # sampled scores all top, so the cut-off admits only them: too few for k = 8,000 -> fallback
    assert set(_top(skewed, 8_000).tolist()) == set(np.argsort(-skewed, kind="stable")[:8_000].tolist())


# Batched queries rank exactly as one query at a time, across batch boundaries.
def test__batched_search_equals_single_searches(tmp_path: Path, write_random_pack) -> None:
    _, vectors = write_random_pack(tmp_path, seed=4)
    queries = truncate(vectors[:20] + np.random.default_rng(4).normal(0, 0.05, (20, MODEL_DIMS)), MODEL_DIMS)
    with Pack(tmp_path) as pack:
        index = Index(pack)
        settings = {"dims": 256, "rarity": -0.25, "limit": 10, "min_score": None}
        assert index.search_many(queries, **settings) == [index.search(query, **settings) for query in queries]


# A boost re-ranks terms by their best boosted sense, as scoring every sense by brute force does.
@pytest.mark.parametrize("seed", range(3))
def test__boost_reranks_by_best_boosted_sense(tmp_path: Path, write_random_pack, seed: int) -> None:
    lexicon, vectors = write_random_pack(tmp_path, seed=seed)
    bonus = np.random.default_rng(seed).uniform(-0.5, 0.5, (len(lexicon.terms), len(vectors))).astype(np.float32)

    with Pack(tmp_path) as pack:
        settings = {"dims": 512, "rarity": 0, "min_score": None}
        boosted = Index(pack).search(vectors[seed], limit=5, boost=lambda t, d: bonus[t, d], **settings)
        similarity = truncate(np.asarray(pack.vectors, np.float32), 512) @ truncate(vectors[seed], 512)

    best = np.full(len(lexicon.terms), -np.inf)
    for sense in lexicon.senses:
        best[sense.term] = max(best[sense.term], similarity[sense.definition] + bonus[sense.term, sense.definition])
    assert [hit.term for hit in boosted] == np.argsort(-best)[:5].tolist()
    assert np.allclose([hit.score for hit in boosted], np.sort(best)[::-1][:5], atol=1e-5)
