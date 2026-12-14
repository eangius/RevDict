from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from revdict.pack import Lexicon, Sense, Term
from revdict_packs.embeddings import embed_all
from revdict_packs.evaluate import TermRanker


# Embeddings come back in input order & cached chunks are never re-embedded.
def test__embedding_resumes_from_cache_in_order(tmp_path: Path) -> None:
    calls: list[int] = []

    def embed(texts: Sequence[str]) -> np.ndarray:
        calls.append(len(texts))
        return np.array([[float(t), 1.0] for t in texts], np.float32)

    texts = [str(i) for i in range(10)]
    first = embed_all(texts, embed, tmp_path, chunk=4)
    assert calls == [4, 4, 2] and first[:, 0].tolist() == list(range(10))

    calls.clear()
    assert np.array_equal(embed_all(texts, embed, tmp_path, chunk=4), first) and calls == []


# A term ranks by its best-matching sense; terms not in the lexicon rank infinite.
def test__term_rank_uses_its_best_matching_sense() -> None:
    lexicon = Lexicon(
        terms=[Term("bank", 0.1), Term("river", 0.1)],
        definitions=["money place", "river edge", "flowing water"],
        senses=[Sense(0, 0, "noun"), Sense(0, 1, "noun"), Sense(1, 2, "noun")],
        spellings=[],
    )
    definitions = np.eye(3, dtype=np.float32)
    query = np.array([[0.0, 1.0, 0.5]], np.float32)  # closest to bank's second sense

    ranker = TermRanker(lexicon)
    assert ranker.ranks(query, definitions, ["bank"]).tolist() == [1]
    assert ranker.ranks(query, definitions, ["river"]).tolist() == [2]
    assert ranker.ranks(query, definitions, ["absent"]).tolist() == [np.inf]


# Term ranking refuses lexicons whose senses are not grouped by term.
def test__term_ranker_rejects_senses_out_of_term_order() -> None:
    lexicon = Lexicon([Term("a", 0.1), Term("b", 0.1)], ["x", "y"], [Sense(1, 0, "noun"), Sense(0, 1, "noun")], [])
    with pytest.raises(ValueError, match="grouped"):
        TermRanker(lexicon)
