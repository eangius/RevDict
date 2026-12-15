"""
ABOUT: Anchor translation glosses to the meaning of the words they translate.

Packs of languages other than English define their words with English glosses, often a bare word ("océano":
"ocean"). A bare word embeds poorly against a description, so each gloss naming an English term is mixed with the
vector of that term's first (most common) English sense. Measured, Spanish (2026-12-15; English Hill et al. 2016
descriptions of a word w, answered by the Spanish terms glossed as w; exhaustive, rarity 0), acc@10 human / seen /
unseen: bare gloss .39 / .29 / .29; English first sense alone .53 / .46 / .43; mean of both .67 / .49 / .46;
mean with the English sense closest to the gloss .51 / .46 / .44.
"""

import re

import numpy as np
import numpy.typing as npt

from revdict.pack import Floats, Lexicon

ARTICLES = ("to ", "a ", "an ", "the ")  # dropped from a gloss's words: "to speak" names the term "speak"


def gloss_words(gloss: str) -> list[str]:
    """
    :param gloss: A definition, e.g. ``"happy, merry (trait); joyous"``.
    :returns: The words it translates to, in order, from its first clause without notes: ``["happy", "merry"]``.
    """
    clause = re.sub(r"\([^)]*\)", "", gloss).split(";")[0]
    words = []
    for part in clause.split(","):
        word = part.strip()
        for article in ARTICLES:
            word = word.removeprefix(article)
        if word.strip():
            words.append(word.strip())
    return words


def anchor(
    lexicon: Lexicon, vectors: Floats, english: Lexicon, english_vectors: npt.NDArray[np.floating]
) -> tuple[Floats, int]:
    """
    :param lexicon: The pack's lexicon, with English glosses as definitions.
    :param vectors: Its definition vectors, one row per definition.
    :param english: The English lexicon whose terms the glosses name.
    :param english_vectors: Its definition vectors (same model and length as ``vectors``).
    :returns: Unit vectors, each gloss naming an English term mixed equally with that term's first sense; and how
        many were anchored. Definitions that are English definitions themselves (from translation tables) are full
        descriptions already, so they stay as they are.
    """
    term_index = {term.text: i for i, term in enumerate(english.terms)}
    first_sense: dict[int, int] = {}  # English term -> its first sense's definition
    for sense in english.senses:
        first_sense.setdefault(sense.term, sense.definition)

    anchored = _unit(np.asarray(vectors, np.float32))
    english_definitions = set(english.definitions)
    rows, sources = [], []
    for row, gloss in enumerate(lexicon.definitions):
        if gloss in english_definitions:
            continue
        named = (term_index.get(word) for word in gloss_words(gloss))
        if (term := next((t for t in named if t in first_sense), None)) is not None:
            rows.append(row)
            sources.append(first_sense[term])
    if rows:
        meanings = _unit(np.asarray(english_vectors[np.array(sources)], np.float32))
        anchored[rows] = _unit(anchored[rows] + meanings)
    return anchored, len(rows)


def _unit(rows: Floats) -> Floats:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return (rows / np.where(norms == 0, 1, norms)).astype(np.float32)
