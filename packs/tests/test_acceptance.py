"""
Acceptance tests of built packs, for every language with a ``pack.toml``: the known answers of its ``[examples]``.
Reads ``packs/build/<lang>/pack``, or ``packs/build/<lang>-sample<N>/pack`` with ``REVDICT_SAMPLE=N``; tests of a
language whose pack isn't built skip.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import revdict
from revdict import storage
from revdict.embed import Embedder
from revdict.pack import MANIFEST, Pack
from revdict_packs.build import Build, PackConfig
from revdict_packs.model import model_folder

SAMPLE = int(os.environ.get("REVDICT_SAMPLE", 0)) or None
EXAMPLES = {lang: PackConfig.load(lang).examples for lang in PackConfig.languages()}


def cases(kind: str) -> list[tuple[str, str, str]]:
    """:returns: ``(lang, *pair)`` for every language's examples of one kind."""
    return [(lang, *pair) for lang, examples in EXAMPLES.items() for pair in getattr(examples, kind)]


@pytest.fixture(scope="module")
def built() -> dict[str, Path]:
    """Built packs by language."""
    packs = {lang: Build(lang, SAMPLE).directory / "pack" for lang in EXAMPLES}
    return {lang: pack for lang, pack in packs.items() if (pack / MANIFEST).exists()}


@pytest.fixture(scope="module")
def engine(built: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Iterator[revdict.Engine]:
    """Engine over every built pack and the build's model, linked into a throwaway data folder."""
    root = tmp_path_factory.mktemp("data")
    links = [(storage.pack_dir(root, lang), pack) for lang, pack in built.items()]
    for link, target in [*links, (storage.model_dir(root), model_folder())]:
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target.resolve(), target_is_directory=True)
    with revdict.Engine(data_dir=root, offline=True) as opened:  # tests the builds, never a download
        yield opened


def require(built: dict[str, Path], *langs: str) -> None:
    if missing := [lang for lang in langs if lang not in built]:
        pytest.skip(f"no built pack for {', '.join(missing)}")


# Translations start from English example words, so English sample builds keep them.
def test__translations_start_from_english_example_words() -> None:
    assert {source for _, source, _ in cases("translations")} <= EXAMPLES["en"].words()


# Each built pack passes its checksums and is a non-empty pack of its language.
@pytest.mark.slow
@pytest.mark.parametrize("lang", EXAMPLES)
def test__pack_is_intact_and_of_its_language(built: dict[str, Path], lang: str) -> None:
    require(built, lang)
    with Pack(built[lang]) as pack:
        pack.verify()
        assert pack.manifest.lang == lang and pack.manifest.counts["terms"] > 0


# An inflected spelling's entry is, or names, its base term (it may have senses of its own, as "dogs" does).
@pytest.mark.slow
@pytest.mark.parametrize(("lang", "form", "term"), cases("inflections"))
def test__inflections_name_their_base_term(built, engine: revdict.Engine, lang: str, form: str, term: str) -> None:
    require(built, lang)
    entry = engine.define(form, input_lang=lang)
    assert term in (entry.term, *entry.form_of)


# A misspelling is not a known word, and its first suggestion is the intended word.
@pytest.mark.slow
@pytest.mark.parametrize(("lang", "misspelling", "word"), cases("misspellings"))
def test__misspelling_suggests_intended_word(built, engine: revdict.Engine, lang: str, misspelling: str, word: str):
    require(built, lang)
    result = engine(misspelling, input_lang=lang)
    assert result.mode == "spell" and result.suggestions[0].term == word


# Similar words of a term's first sense include an obvious synonym.
@pytest.mark.slow
@pytest.mark.parametrize(("lang", "term", "synonym"), cases("synonyms"))
def test__similar_words_include_a_synonym(built, engine: revdict.Engine, lang: str, term: str, synonym: str) -> None:
    require(built, lang)
    assert synonym in [match.term for match in engine.similar(term, input_lang=lang, limit=10)[0].matches]


# A plain description finds its word within the top 10.
@pytest.mark.slow
@pytest.mark.parametrize(("lang", "description", "word"), cases("descriptions"))
def test__description_finds_word_in_top_10(built, engine: revdict.Engine, lang: str, description: str, word: str):
    require(built, lang)
    assert word in [match.term for match in engine.reverse(description, output_lang=lang, limit=10).matches]


# An English word translates to its usual equivalent among the 10 most similar words of the other language.
@pytest.mark.slow
@pytest.mark.parametrize(("lang", "english", "word"), cases("translations"))
def test__english_word_translates(built, engine: revdict.Engine, lang: str, english: str, word: str) -> None:
    require(built, "en", lang)
    groups = engine.translate(english, input_lang="en", output_lang=lang, limit=10)
    assert word in [match.term for match in groups[0].matches]


# The low-memory model setting changes speed and memory only, never the vectors (packs are built with it off).
@pytest.mark.slow
def test__low_memory_setting_keeps_vectors_identical() -> None:
    texts = [description for _, description, _ in cases("descriptions")]
    lean, fast = (Embedder(model_folder(), low_memory=setting) for setting in (True, False))
    assert np.array_equal(lean.documents(texts), fast.documents(texts))
    assert all(np.array_equal(lean.query(text), fast.query(text)) for text in texts)
