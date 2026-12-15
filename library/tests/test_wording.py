from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from revdict.embed import MODEL_DIMS
from revdict.pack import Lexicon, Pack, Sense, Term, write_pack
from revdict.wording import OVERLAP_WEIGHT, POS_PENALTY, Wording, expected_pos

DEFINITIONS = ["a large body of salt water", "the state of a thing", "to add salts", "of a sort"]
PARTS = ["noun", "noun", "verb", "adj"]  # of each definition's one term


@pytest.fixture
def wording(tmp_path: Path) -> Iterator[Wording]:
    """Over a pack where term i has only definition i, and "of" and "a" are the commonest words."""
    lexicon = Lexicon(
        terms=[Term(f"t{i}", 1e-5) for i in range(len(DEFINITIONS))],
        definitions=DEFINITIONS,
        senses=[Sense(i, i, pos) for i, pos in enumerate(PARTS)],
        spellings=[],
    )
    write_pack(tmp_path, lexicon, np.ones((len(DEFINITIONS), MODEL_DIMS), np.float32), lang="xx", model="m", sources={})
    with Pack(tmp_path) as pack:
        yield Wording(pack)


def scores(wording: Wording, query: str, lang: str = "xx") -> list[float]:
    """:returns: Boost of each definition."""
    rows = np.arange(len(DEFINITIONS))
    return wording.boost(query, lang)(rows, rows).tolist()


# Sharing informative words counts more than sharing common ones; case and plural "s" don't matter.
def test__shared_informative_words_raise_the_score(wording: Wording) -> None:
    sea, state, add, sort = scores(wording, "bodies of SALT waters")
    assert sea > add > sort > 0
    assert state == sort  # both share only "of"
    assert scores(wording, DEFINITIONS[0])[0] == pytest.approx(OVERLAP_WEIGHT)  # every word shared: the most


# A description sharing no words, or holding none, changes nothing.
@pytest.mark.parametrize("query", ["océano inmenso", "42 !?"])
def test__no_shared_words_leaves_scores_unchanged(wording: Wording, query: str) -> None:
    assert scores(wording, query) == [0] * len(DEFINITIONS)


# Senses of another part of speech lose points, only in languages with rules: elsewhere all are treated alike.
def test__unexpected_part_of_speech_is_penalised_where_rules_exist(wording: Wording) -> None:
    lost = np.subtract(scores(wording, "to season", "xx"), scores(wording, "to season", "en"))
    assert lost == pytest.approx([POS_PENALTY, POS_PENALTY, 0, POS_PENALTY])


# English descriptions say what kind of word they describe by how they open; other text says nothing.
def test__description_opening_tells_part_of_speech() -> None:
    assert "noun" in (expected_pos("A vast body of water", "en") or ())
    assert "verb" in (expected_pos("to move fast", "en") or ())
    assert expected_pos("together with others", "en") is None  # "to" must be a whole word
    assert expected_pos("a menudo", "es") is None
