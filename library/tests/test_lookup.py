from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import revdict
from revdict import storage
from revdict.embed import MODEL_DIMS, MODEL_ID
from revdict.pack import Lexicon, Sense, Term, truncate, write_pack

TERMS = {  # text -> (frequency, [definition indices]); "sea" and "ocean" share a definition, as synonyms do
    "Ocean": (1e-7, [7]),
    "dog": (1e-4, [1]),
    "hound": (1e-6, [1, 8]),
    "hounds": (1e-7, [10]),
    "leaf": (3e-5, [5]),
    "leave": (2e-4, [6]),
    "ocean": (5e-5, [0, 9]),
    "salt water": (1e-6, [9]),
    "sea": (1e-4, [0]),
    "the": (5e-2, [4]),
    "tommyrot": (1e-8, [3]),
    "tomorrow": (1e-4, [2]),
}
DEFINITIONS = [
    "a large body of salt water",
    "a domesticated canine",
    "the day after today",
    "nonsense",
    "the definite article",
    "part of a plant",
    "to go away",
    "the ocean personified",
    "to pursue relentlessly",
    "water containing salt",
    "a pack of hunting dogs",
]
SPELLINGS = [("dogs", "dog"), ("hounds", "hound"), ("leaves", "leaf"), ("leaves", "leave")]
IPA = "/\u02c8o\u028a\u0283\u0259n/"  # escaped: IPA letters look like ASCII ones


@pytest.fixture
def rd(tmp_path: Path) -> Iterator[revdict.Engine]:
    """Offline engine over a small hand-made pack with random vectors; no model, as these lookups need none."""
    texts = sorted(TERMS)
    lexicon = Lexicon(
        terms=[Term(text, TERMS[text][0], IPA if text == "ocean" else None) for text in texts],
        definitions=DEFINITIONS,
        senses=[Sense(i, d, "noun") for i, text in enumerate(texts) for d in TERMS[text][1]],
        spellings=[(form, texts.index(base)) for form, base in SPELLINGS],
    )
    vectors = truncate(np.random.default_rng(0).normal(size=(len(DEFINITIONS), MODEL_DIMS)), MODEL_DIMS)
    write_pack(storage.pack_dir(tmp_path, "xx"), lexicon, vectors, lang="xx", model=MODEL_ID, sources={})
    other = Lexicon(  # a second language whose words share the first pack's sea / dog definitions
        terms=[Term("mar", 1e-4), Term("perro", 1e-4)],
        definitions=[DEFINITIONS[0], DEFINITIONS[1]],
        senses=[Sense(0, 0, "noun"), Sense(1, 1, "noun")],
        spellings=[],
    )
    write_pack(storage.pack_dir(tmp_path, "yy"), other, vectors[:2], lang="yy", model=MODEL_ID, sources={})
    with revdict.Engine("xx", data_dir=tmp_path, offline=True, rarity=0) as engine:
        yield engine


# An entry lists the term's senses in dictionary order, with its pronunciation.
def test__define_gives_senses_in_order(rd: revdict.Engine) -> None:
    entry = rd.define("ocean")
    assert (entry.term, entry.query, entry.lang, entry.ipa) == ("ocean", "ocean", "xx", IPA)
    assert [sense.definition for sense in entry.senses] == [DEFINITIONS[0], DEFINITIONS[9]]


# Inflections resolve to their (most frequent) base; exact case wins, then any case.
@pytest.mark.parametrize(
    ("query", "term"), [("dogs", "dog"), ("leaves", "leave"), ("Ocean", "Ocean"), ("OCEAN", "ocean"), ("DOGS", "dog")]
)
def test__define_resolves_spellings_and_case(rd: revdict.Engine, query: str, term: str) -> None:
    assert rd.define(query).term == term


# A spelling that is also a term keeps its own entry and names the terms it is a form of.
def test__entry_names_the_bases_of_its_query(rd: revdict.Engine) -> None:
    assert (rd.define("hounds").term, rd.define("hounds").form_of) == ("hounds", ("hound",))
    assert (rd.define("leaves").term, rd.define("leaves").form_of) == ("leave", ("leaf",))
    assert rd.define("dog").form_of == ()


# Unknown terms raise TermNotFoundError, a KeyError carrying spelling suggestions.
def test__unknown_term_suggests_spellings(rd: revdict.Engine) -> None:
    with pytest.raises(KeyError) as missing:
        rd["tommorow"]
    assert isinstance(missing.value, revdict.TermNotFoundError)
    assert [s.term for s in missing.value.suggestions][:2] == ["tomorrow", "tommyrot"]  # tie broken by frequency
    assert "did you mean tomorrow" in str(missing.value)


# The engine is a read-only mapping of its language's terms.
def test__engine_is_a_mapping_of_terms(rd: revdict.Engine) -> None:
    assert not rd._languages and bool(rd) and not rd._languages  # truthiness loads nothing
    assert "dogs" in rd and "Salt  Water" in rd and "unicorn" not in rd and 3 not in rd
    assert rd["sea"].term == rd["sea", "xx"].term == "sea"
    assert len(rd) == len(TERMS) and list(rd) == sorted(TERMS)
    assert repr(rd).startswith("Engine(input_lang='xx'")


# Similar terms come per sense, from shared or nearby definitions, never the term itself.
def test__similar_groups_by_sense(rd: revdict.Engine) -> None:
    groups = rd.similar("ocean")
    assert [group.sense.definition for group in groups] == [DEFINITIONS[0], DEFINITIONS[9]]
    assert groups[0].matches[0].term == "sea" and groups[0].matches[0].score == pytest.approx(1, abs=1e-3)
    assert groups[1].matches[0].term == "salt water"
    assert all(match.term != "ocean" for group in groups for match in group.matches)
    assert [g.sense for g in rd.similar("ocean", sense=1, limit=2)] == [groups[1].sense]
    assert all(len(group.matches) <= 2 for group in rd.similar("ocean", limit=2))
    with pytest.raises(IndexError):
        rd.similar("ocean", sense=5)
    assert revdict.Engine.translate is revdict.Engine.similar


# Words come back in the call's input language unless an output language is given: then they are translations.
def test__output_language_follows_each_call(rd: revdict.Engine) -> None:
    assert [m.term for m in rd.similar("mar", input_lang="yy")[0].matches] == ["perro"]
    assert rd.translate("sea", output_lang="yy")[0].matches[0].term == "mar"
    assert rd.translate("mar", input_lang="yy", output_lang="xx")[0].matches[0].term in ("ocean", "sea")
    assert rd("perros", input_lang="yy").mode == "spell"


# Calling the engine routes: known term → entry + similar; unknown word → spelling; else → reverse lookup.
def test__call_routes_by_what_the_text_is(rd: revdict.Engine) -> None:
    defined = rd("dogs")
    assert (defined.mode, defined.entry.term, defined.similar[0].matches[0].term) == ("define", "dog", "hound")
    spelled = rd("tommorow")
    assert (spelled.mode, spelled.word, spelled.suggestions[0].term) == ("spell", "tommorow", "tomorrow")
    with pytest.raises(revdict.NotInstalledError) as reverse:  # reverse lookup needs the model, absent here
        rd("a canine that hunts")
    assert reverse.value.lang is None
    with pytest.raises(NotImplementedError):
        rd("${dog} that hunts")


# Spelling checks are case-insensitive, put a known word first, and validate their settings.
def test__spell_checks_words(rd: revdict.Engine) -> None:
    assert [(s.term, s.distance) for s in rd.spell("Tomorrow", limit=1)] == [("tomorrow", 0)]
    assert [s.term for s in rd.spell("teh")] == ["the", "sea"]  # 1 edit (a swap), then 2
    with pytest.raises(ValueError):
        rd.spell("dog", max_distance=-1)
