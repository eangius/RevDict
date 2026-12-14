"""Acceptance tests of a built English pack. Run on a sample build with REVDICT_PACK=packs/build/en-sample<N>/pack."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

import revdict
from revdict import storage
from revdict.pack import Pack
from revdict_packs import BUILD_DIR, DOWNLOADS_DIR
from revdict_packs.build import PackConfig

PACK = Path(os.environ.get("REVDICT_PACK", BUILD_DIR / "en" / "pack"))
SPELLINGS = [("dogs", "dog")]  # (inflected form, base term)
DESCRIPTIONS = [("a vast body of salt water", "ocean"), ("the day after today", "tomorrow")]  # (description, word)


@pytest.fixture(scope="module")
def pack() -> Iterator[Pack]:
    if not (PACK / "manifest.json").exists():
        pytest.skip(f"no pack at {PACK}")
    with Pack(PACK) as opened:
        yield opened


@pytest.fixture(scope="module")
def engine(pack: Pack, tmp_path_factory: pytest.TempPathFactory) -> Iterator[revdict.Engine]:
    """Engine over the built pack and the build's model, linked into a throwaway data folder."""
    root = tmp_path_factory.mktemp("data")
    for link, target in ((storage.pack_dir(root, "en"), PACK), (storage.model_dir(root), DOWNLOADS_DIR)):
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target.resolve(), target_is_directory=True)
    with revdict.Engine("en", data_dir=root) as opened:
        yield opened


# Every word these tests use is a probe, so sample builds keep it.
def test__words_used_here_are_kept_in_sample_builds() -> None:
    used = {word for _, word in SPELLINGS + DESCRIPTIONS}
    assert used <= set(PackConfig.load("en").probes)


# Built pack passes its checksums & is a non-empty English pack.
@pytest.mark.slow
def test__pack_is_intact_and_english(pack: Pack) -> None:
    pack.verify()
    assert pack.manifest.lang == "en" and pack.manifest.counts["terms"] > 0


# Inflected spellings resolve to their base term.
@pytest.mark.slow
@pytest.mark.parametrize(("form", "term"), SPELLINGS)
def test__inflections_resolve_to_base_form(pack: Pack, form: str, term: str) -> None:
    query = "SELECT t.text FROM spellings s JOIN terms t ON t.id = s.term WHERE s.form = ?"
    assert (term,) in pack.db.execute(query, (form,)).fetchall()


# A plain description finds its word within the top 10.
@pytest.mark.slow
@pytest.mark.parametrize(("description", "word"), DESCRIPTIONS)
def test__description_finds_word_in_top_10(engine: revdict.Engine, description: str, word: str) -> None:
    assert word in [match.term for match in engine.reverse(description, limit=10).matches]
