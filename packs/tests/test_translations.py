import json
from pathlib import Path

from revdict.pack import Lexicon, Sense, Term
from revdict_packs.translations import add_translations, read_translations

ENGLISH = Lexicon(
    terms=[Term("dog", 1e-4), Term("tomorrow", 1e-4)],
    definitions=["A domesticated canine.", "To follow.", "The day after today."],
    senses=[Sense(0, 0, "noun"), Sense(0, 1, "verb", ("transitive",)), Sense(1, 2, "adverb")],
    spellings=[],
)
SPANISH = Lexicon(
    terms=[Term("mañana", 1e-4), Term("perro", 1e-4), Term("seguir", 1e-4)],
    definitions=["tomorrow", "dog"],
    senses=[Sense(0, 0, "adverb"), Sense(1, 1, "noun")],
    spellings=[],
)


# Translations are read per English sense, from sense-level tables and from entry-level ones resolved by score.
def test__translations_are_read_with_their_english_sense(tmp_path: Path) -> None:
    entries = [
        {
            "word": "dog",
            "senses": [
                {"glosses": ["A  domesticated canine."], "translations": [{"code": "es", "word": "perro (masc.)"}]},
                {"glosses": ["To follow."], "translations": [{"code": "fr", "word": "suivre"}]},
            ],
            "translations": [{"code": "es", "word": "seguir", "_dis1": "10 90"}, {"code": "es", "word": "x"}],
        },
        {"word": "cat", "senses": [{"glosses": ["A feline."]}]},
    ]
    path = tmp_path / "en.jsonl"
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    assert list(read_translations(path, "es")) == [
        ("dog", "A domesticated canine.", "perro"),
        ("dog", "To follow.", "seguir"),
    ]


# Listed words gain the English sense after their own; unknown words, unknown senses and repeats add nothing.
def test__translated_words_gain_the_english_sense() -> None:
    translations = [
        ("dog", "A domesticated canine.", "perro"),
        ("dog", "A domesticated canine.", "perro"),  # repeat
        ("dog", "To follow.", "seguir"),
        ("dog", "A domesticated canine.", "can"),  # not a Spanish term here
        ("dog", "Not an English sense.", "perro"),
        ("tomorrow", "The day after today.", "mañana"),
    ]
    lexicon, added = add_translations(SPANISH, ENGLISH, translations)
    senses = [(lexicon.terms[s.term].text, lexicon.definitions[s.definition], s.pos, s.tags) for s in lexicon.senses]
    assert added == 3
    assert senses == [
        ("mañana", "tomorrow", "adverb", ()),
        ("mañana", "The day after today.", "adverb", ()),
        ("perro", "dog", "noun", ()),
        ("perro", "A domesticated canine.", "noun", ()),
        ("seguir", "To follow.", "verb", ("transitive",)),
    ]
