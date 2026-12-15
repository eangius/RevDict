"""
ABOUT: scores how well a definition's wording fits a description, which embeddings blur: the words they share, and
whether the term is the kind of word described ("a vast body …" → noun). Model-free.
"""

import math
import re
from collections import Counter
from collections.abc import Callable

import numpy as np

from revdict.pack import Floats, Ints, Pack

OVERLAP_WEIGHT = 0.1  # added when a definition holds every query word; English acc@10 +.03 to +.05 on every test set
POS_PENALTY = 0.02  # taken off senses of another part of speech: small, as the rules below only guess
SAMPLE_SIZE = 5_000  # definitions read to learn which words are common: enough to tell "of" from "salt"

# How descriptions open in a language → parts of speech the described word may have. Languages without rules get no
# part-of-speech preference. "phrase" fits either way.
POS_RULES: dict[str, tuple[tuple[re.Pattern[str], frozenset[str]], ...]] = {
    "en": (
        (
            re.compile(r"(a|an|the|one|someone|something|person|people|any|your|place)\b", re.IGNORECASE),
            frozenset({"noun", "name", "phrase"}),
        ),
        (re.compile(r"to\b", re.IGNORECASE), frozenset({"verb", "phrase"})),
    ),
}

Boost = Callable[[Ints, Ints], Floats]  # (terms, definitions), one pair per sense -> score to add to each


class Wording:
    """Wording scores over one open pack. Definitions are English in every pack, whatever its language."""

    def __init__(self, pack: Pack) -> None:
        """
        :param pack: Open pack; it must stay open while this is used.
        """
        self._pack = pack
        sample = pack.sample_definitions(SAMPLE_SIZE)
        self._sample_size = len(sample)
        self._containing = Counter(word for definition in sample for word in _words(definition))

    def boost(self, query: str, lang: str) -> Boost:
        """
        :param query: Description being looked up.
        :param lang: Language of ``query``; picks its part-of-speech rules.
        :returns: Function scoring senses against ``query``: up to :data:`OVERLAP_WEIGHT` for shared words, less
            :data:`POS_PENALTY` for an unexpected part of speech.
        """
        weights = {word: self._informativeness(word) for word in _words(query)}
        total = sum(weights.values()) or 1.0
        expected = expected_pos(query, lang)

        def score(terms: Ints, definitions: Ints) -> Floats:
            senses = self._pack.senses_of(terms, definitions)
            out = np.empty(len(terms), np.float32)
            for row, key in enumerate(zip(terms.tolist(), definitions.tolist(), strict=True)):
                text, parts = senses[key]
                shared = sum(weights[word] for word in weights.keys() & _words(text)) / total
                mismatch = expected is not None and expected.isdisjoint(parts)
                out[row] = OVERLAP_WEIGHT * shared - POS_PENALTY * mismatch
            return out

        return score

    def _informativeness(self, word: str) -> float:
        """Inverse document frequency over the sample: near 0 for "of", highest for words absent from it."""
        return math.log((self._sample_size + 1) / (self._containing[word] + 1))


def expected_pos(query: str, lang: str) -> frozenset[str] | None:
    """
    :param query: Description of a word.
    :param lang: Language of ``query``.
    :returns: Parts of speech the described word may have; ``None`` if the language has no rules or none applies.
    """
    return next((parts for opening, parts in POS_RULES.get(lang, ()) if opening.match(query)), None)


def _words(text: str) -> set[str]:
    """Distinct words, ignoring case and final "s", so singulars and plurals meet."""
    return {word.rstrip("s") for word in re.findall(r"[^\W\d_]+", text.lower())} - {""}
