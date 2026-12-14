from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from revdict.embed import MODEL_DIMS, MODEL_ID
from revdict.pack import Lexicon, Sense, Term, truncate, write_pack

WritePack = Callable[..., tuple[Lexicon, np.ndarray]]


@pytest.fixture
def write_random_pack() -> WritePack:
    """Factory writing a random pack (terms sharing definitions, random frequencies) and returning its inputs."""

    def write(
        directory: Path,
        *,
        seed: int = 0,
        terms: int = 40,
        definitions: int = 60,
        lang: str = "xx",
        model: str = MODEL_ID,
    ) -> tuple[Lexicon, np.ndarray]:
        rng = np.random.default_rng(seed)
        senses = [
            Sense(term, int(definition), "noun")
            for term in range(terms)
            for definition in sorted(set(rng.integers(0, definitions, rng.integers(1, 4))))
        ]
        lexicon = Lexicon(
            terms=[Term(f"t{i:03}", float(10 ** rng.uniform(-9, -2))) for i in range(terms)],
            definitions=[f"definition {i}" for i in range(definitions)],
            senses=senses,
            spellings=[],
        )
        vectors = truncate(rng.normal(size=(definitions, MODEL_DIMS)), MODEL_DIMS)
        write_pack(directory, lexicon, vectors, lang=lang, model=model, sources={})
        return lexicon, vectors

    return write
