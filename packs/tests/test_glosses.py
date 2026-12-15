import numpy as np
import pytest

from revdict.pack import Lexicon, Sense, Term
from revdict_packs.glosses import anchor, gloss_words


# A gloss names the words of its first clause, without notes or leading articles.
@pytest.mark.parametrize(
    ("gloss", "words"),
    [
        ("ocean", ["ocean"]),
        ("happy, merry (trait); joyous", ["happy", "merry"]),
        ("to talk; to speak", ["talk"]),
        ("dog (the species Canis familiaris, sometimes)", ["dog"]),
        ("(rare) the morning", ["morning"]),
        ("(slang)", []),
    ],
)
def test__gloss_names_its_first_clause_words(gloss: str, words: list[str]) -> None:
    assert gloss_words(gloss) == words


# A gloss naming an English term is mixed equally with that term's first sense; other glosses only get unit length.
def test__glosses_are_anchored_to_first_english_sense() -> None:
    rng = np.random.default_rng(0)
    english = Lexicon(
        terms=[Term("ocean", 1e-5), Term("sea", 1e-5)],
        definitions=["a vast body of salt water", "salt water", "the sea personified"],
        senses=[Sense(0, 0, "noun"), Sense(0, 2, "noun"), Sense(1, 1, "noun")],
        spellings=[],
    )
    lexicon = Lexicon(
        terms=[Term("océano", 1e-6), Term("cosa", 1e-6)],
        definitions=["an ocean (a body of water)", "thingamajig"],
        senses=[Sense(0, 0, "noun"), Sense(1, 1, "noun")],
        spellings=[],
    )
    vectors, english_vectors = rng.normal(size=(2, 8)) * 3, rng.normal(size=(3, 8))
    anchored, count = anchor(lexicon, vectors.astype(np.float32), english, english_vectors.astype(np.float16))

    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
    assert count == 1
    assert np.allclose(anchored[0], unit(unit(vectors[0]) + unit(english_vectors[0])), atol=1e-3)
    assert np.allclose(anchored[1], unit(vectors[1]), atol=1e-6)


# A definition that is itself an English definition (from a translation table) is not anchored.
def test__english_definitions_are_not_anchored() -> None:
    english = Lexicon(terms=[Term("sea", 1e-5)], definitions=["salt water"], senses=[Sense(0, 0, "noun")], spellings=[])
    lexicon = Lexicon(terms=[Term("mar", 1e-5)], definitions=["salt water"], senses=[Sense(0, 0, "noun")], spellings=[])
    vectors = np.random.default_rng(0).normal(size=(1, 8)).astype(np.float32)
    anchored, count = anchor(lexicon, vectors, english, np.ones((1, 8), np.float16))
    assert count == 0 and np.allclose(anchored[0], vectors[0] / np.linalg.norm(vectors[0]))
