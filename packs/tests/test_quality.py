from revdict.pack import Lexicon, Sense, Term
from revdict_packs.quality import accuracy, hold_out, without

ENGLISH = Lexicon(
    terms=[Term("dog", 1e-4), Term("tomorrow", 1e-4)],
    definitions=["A domesticated canine.", "To follow.", "The day after today."],
    senses=[Sense(0, 0, "noun"), Sense(0, 1, "verb"), Sense(1, 2, "adverb")],
    spellings=[],
)


# acc@1 counts a correct first answer; acc@10 any correct answer among the first 10.
def test__accuracy_counts_first_and_top_10_answers() -> None:
    ranked = [(["perro", "can"], {"perro"}), (["can", "perro"], {"perro"}), (["gato"], {"perro"}), ([], {"perro"})]
    assert accuracy(ranked) == {"cases": 4, "acc@1": 0.25, "acc@10": 0.5}


# Held-out senses are numbered as Engine numbers them, keep only pack terms, and lose exactly their translations.
def test__held_out_translations_are_removed_from_the_pack() -> None:
    translations = [
        ("dog", "To follow.", "seguir"),
        ("dog", "A domesticated canine.", "perro"),
        ("dog", "A domesticated canine.", "pichicho"),  # not a pack term
        ("tomorrow", "The day after today.", "mañana"),
    ]
    spanish = Lexicon(
        terms=[Term("mañana", 1e-4), Term("perro", 1e-4), Term("seguir", 1e-4)],
        definitions=["tomorrow", "A domesticated canine.", "To follow.", "The day after today."],
        senses=[Sense(0, 0, "adverb"), Sense(0, 3, "adverb"), Sense(1, 1, "noun"), Sense(2, 2, "verb")],
        spellings=[],
    )
    held_out = hold_out(translations, ENGLISH, {"mañana", "perro", "seguir"})
    assert held_out == {("dog", 0): {"perro"}, ("dog", 1): {"seguir"}, ("tomorrow", 0): {"mañana"}}

    kept = without(spanish, ENGLISH, {("dog", 0): {"perro"}})
    assert [(kept.terms[s.term].text, kept.definitions[s.definition]) for s in kept.senses] == [
        ("mañana", "tomorrow"),
        ("mañana", "The day after today."),
        ("seguir", "To follow."),
    ]
