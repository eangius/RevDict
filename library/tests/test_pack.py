from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from revdict import PackError
from revdict.embed import MODEL_DIMS, MODEL_ID
from revdict.pack import DIMS, Lexicon, Pack, Sense, Term, truncate, write_pack

words = st.text(min_size=1, max_size=12)
tags = st.lists(st.from_regex(r"[a-z-]+", fullmatch=True), max_size=3).map(tuple)


@st.composite
def lexicons(draw: st.DrawFn) -> Lexicon:
    texts = sorted(draw(st.sets(words, min_size=1, max_size=8)))
    definitions = draw(st.lists(st.text(max_size=40), min_size=1, max_size=8, unique=True))
    pick = st.integers(0, len(definitions) - 1)
    return Lexicon(
        terms=[Term(text, draw(st.floats(0, 1)), draw(st.none() | words)) for text in texts],
        definitions=definitions,
        senses=[Sense(i, draw(pick), draw(words), draw(tags)) for i in range(len(texts))],
        spellings=draw(st.lists(st.tuples(words, st.integers(0, len(texts) - 1)), max_size=4)),
    )


# A written pack reads back identical text, and its int8 vectors keep cosine order (> 0.999).
@settings(max_examples=25, deadline=None)
@given(lexicon=lexicons(), seed=st.integers(0, 2**32 - 1))
def test__pack_round_trips_text_and_preserves_vector_cosines(
    tmp_path_factory: pytest.TempPathFactory, lexicon: Lexicon, seed: int
) -> None:
    vectors = truncate(np.random.default_rng(seed).normal(size=(len(lexicon.definitions), MODEL_DIMS)), MODEL_DIMS)
    directory = tmp_path_factory.mktemp("pack")
    manifest = write_pack(directory, lexicon, vectors, lang="xx", model="m", sources={})

    with Pack(directory) as pack:
        pack.verify()
        assert pack.manifest == manifest
        assert Lexicon.load(directory / "lexicon.sqlite") == lexicon
        cosines = np.sum(truncate(pack.vectors.astype(np.float32), DIMS) * truncate(vectors, DIMS), axis=1)
        assert np.all(cosines > 0.999)  # int8 storage keeps search order


# Packs with a corrupt file or an unsupported format version are refused.
def test__corrupt_or_unsupported_packs_are_rejected(tmp_path: Path) -> None:
    lexicon = Lexicon([Term("a", 0.1)], ["first letter"], [Sense(0, 0, "noun")], [])
    manifest = write_pack(tmp_path, lexicon, np.ones((1, MODEL_DIMS), np.float32), lang="xx", model="m", sources={})

    vectors = tmp_path / "vectors.npy"
    vectors.write_bytes(vectors.read_bytes()[:-1] + b"\x00")
    with Pack(tmp_path) as pack, pytest.raises(PackError, match="checksum"):
        pack.verify()

    (tmp_path / "manifest.json").write_text(
        (tmp_path / "manifest.json").read_text().replace('"format_version": 1', '"format_version": 99')
    )
    with pytest.raises(PackError, match="format version"):
        Pack(tmp_path)
    assert manifest.format_version == 1


# Opening a pack for the wrong language or embedding model fails before anything is mapped.
@pytest.mark.parametrize("expected", [{"lang": "yy"}, {"model": "another-model"}])
def test__packs_for_another_language_or_model_are_refused(
    tmp_path: Path, write_random_pack, expected: dict[str, str]
) -> None:
    write_random_pack(tmp_path, lang="xx")
    with Pack(tmp_path, lang="xx", model=MODEL_ID):
        pass
    with pytest.raises(PackError, match="expected"):
        Pack(tmp_path, **expected)
