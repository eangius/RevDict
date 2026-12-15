from hypothesis import given, settings
from hypothesis import strategies as st

from revdict.spell import Speller

WORDS = st.text(alphabet="abcde", min_size=1, max_size=7)


def reference_distance(a: str, b: str) -> int:
    """Optimal string alignment distance, the textbook way."""
    table = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                table[i][j] = min(table[i][j], table[i - 2][j - 2] + 1)
    return table[len(a)][len(b)]


# Suggestions are exactly the words within the distance, by distance, then frequency, then spelling.
@settings(max_examples=200, deadline=None)
@given(words=st.lists(WORDS, min_size=1, max_size=40, unique=True), word=WORDS, max_distance=st.integers(0, 3))
def test__suggestions_match_brute_force(words: list[str], word: str, max_distance: int) -> None:
    frequencies = [1.0 / (i + 1) for i in range(len(words))]
    expected = sorted(
        (
            (w, reference_distance(word, w), f)
            for w, f in zip(words, frequencies, strict=True)
            if reference_distance(word, w) <= max_distance
        ),
        key=lambda s: (s[1], -s[2], s[0]),
    )
    assert Speller(words, frequencies).suggest(word, max_distance, limit=len(words)) == expected


# Case is ignored for matching; of spellings equal but for case, a term beats a variant and lowercase beats capitals.
def test__spelling_ignores_case() -> None:
    speller = Speller(["Paris", "paris", "WEIRD", "weird"], [1e-4, 1e-7, 1e-3, 1e-5], [True, True, False, True])
    assert speller.suggest("PARIS", 0, 5) == [("paris", 0, 1e-7)]
    assert speller.suggest("weirdd", 1, 5) == [("weird", 1, 1e-5)]


# At equal distance a lowercase word suggests common words before names, whatever their frequency.
def test__lowercase_word_suggests_common_words_first() -> None:
    speller = Speller(["Petrino", "petrichor", "the"], [1e-6, 1e-8, 0.05])
    assert [s for s, _, _ in speller.suggest("petrikor", 2, 5)] == ["petrichor", "Petrino"]
    assert [s for s, _, _ in speller.suggest("Teh", 1, 5)] == ["the"]  # adjacent swap is one edit


# A variant shares its base word's frequency, so at equal distance the base word comes first.
def test__terms_come_before_their_variants() -> None:
    speller = Speller(["to-morrow", "tomorrow"], [1e-4, 1e-4], [False, True])
    assert [s for s, _, _ in speller.suggest("tommorow", 2, 5)] == ["tomorrow", "to-morrow"]
