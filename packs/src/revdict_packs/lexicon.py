"""kaikki.org Wiktionary entries → slim, deduplicated, frequency-filtered Lexicon."""

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path
from typing import Any

from wordfreq import word_frequency

from revdict.pack import Lexicon, Sense, Term

Entry = dict[str, Any]  # one kaikki.org JSONL record: a word with one part of speech
PRONUNCIATION = re.compile(r"/[^/]+/|\[[^\]]+\]")  # whole IPA only: kaikki splits some at commas into fragments


def read_entries(path: Path) -> Iterator[Entry]:
    """Stream kaikki JSONL, one word entry per line."""
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def build_lexicon(entries: Iterable[Entry], lang: str) -> Lexicon:
    """
    Keep glossed senses of words wordfreq knows; inflection and variant senses become spelling-only forms.

    Identical definitions are stored once, so each is embedded once.

    :param entries: kaikki.org word entries of one language, e.g. from :func:`read_entries`.
    :param lang: Language code understood by wordfreq.
    :returns: Lexicon with terms sorted, senses grouped by term, and only frequency-known words and forms.
    """

    @cache
    def frequency(word: str) -> float:  # 0.0: unknown to wordfreq, so the word is dropped
        return word_frequency(word, lang) if word else 0.0

    glossed: dict[str, list[tuple[str, str, tuple[str, ...]]]] = defaultdict(list)  # word -> (gloss, pos, tags)
    forms: set[tuple[str, str]] = set()  # (form, base word)
    ipa: dict[str, str] = {}

    for entry in entries:
        word = entry.get("word", "")
        if not frequency(word):
            continue
        for sense in entry.get("senses", ()):
            tags = tuple(sense.get("tags", ()))
            bases = [b["word"] for b in [*sense.get("form_of", ()), *sense.get("alt_of", ())] if b.get("word")]
            if bases or {"form-of", "alt-of"} & set(tags):
                if "misspelling" not in tags:  # else the spell checker would accept "recieve" as a known word
                    forms.update((word, base) for base in bases if base != word)
            elif glosses := sense.get("glosses"):
                glossed[word].append((" ".join(glosses[-1].split()), entry.get("pos", ""), tags))
        sounds = (s.get("ipa", "") for s in entry.get("sounds", ()))
        if word not in ipa and (sound := next((s for s in sounds if PRONUNCIATION.fullmatch(s)), None)):
            ipa[word] = sound

    texts = sorted(glossed)
    index = {text: i for i, text in enumerate(texts)}
    definitions: dict[str, int] = {}
    senses: list[Sense] = []
    for i, text in enumerate(texts):
        seen: set[tuple[int, str]] = set()
        for gloss, pos, tags in glossed[text]:
            definition = definitions.setdefault(gloss, len(definitions))
            if (definition, pos) not in seen:
                seen.add((definition, pos))
                senses.append(Sense(i, definition, pos, tags))

    return Lexicon(
        terms=[Term(text, frequency(text), ipa.get(text)) for text in texts],
        definitions=list(definitions),
        senses=senses,
        spellings=sorted((form, index[base]) for form, base in forms if base in index and frequency(form)),
    )
