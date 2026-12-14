from revdict.pack import Sense
from revdict_packs.lexicon import build_lexicon

ENTRIES = [
    {
        "word": "dog",
        "pos": "noun",
        "sounds": [{"ipa": "/dɒg/"}],
        "senses": [{"glosses": ["A  mammal."]}, {"glosses": ["A mammal."]}],
    },
    {"word": "dog", "pos": "verb", "senses": [{"glosses": ["To follow."], "tags": ["transitive"]}]},
    {
        "word": "dogs",
        "pos": "noun",
        "senses": [{"glosses": ["plural of dog"], "form_of": [{"word": "dog"}], "tags": ["form-of"]}],
    },
    {"word": "hound", "pos": "noun", "senses": [{"glosses": ["Any dog.", "A mammal."]}]},
    {"word": "zzxqvjk", "pos": "noun", "senses": [{"glosses": ["Not a word wordfreq knows."]}]},
]


# Lexicon keeps known words only, stores each definition once & moves form-of entries to spellings.
def test__slims_dedupes_and_filters_by_frequency() -> None:
    lexicon = build_lexicon(ENTRIES, "en")

    assert [t.text for t in lexicon.terms] == ["dog", "hound"]  # form-only and unknown words dropped
    assert all(t.frequency > 0 for t in lexicon.terms) and lexicon.terms[0].ipa == "/dɒg/"
    assert lexicon.definitions == ["A mammal.", "To follow."]  # whitespace-normalised, stored once
    assert lexicon.senses == [Sense(0, 0, "noun"), Sense(0, 1, "verb", ("transitive",)), Sense(1, 0, "noun")]
    assert lexicon.spellings == [("dogs", 0)]
