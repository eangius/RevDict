"""
ABOUT: Senses from translation tables. English Wiktionary lists, per English sense, its translations into other
languages; each listed word of another language gains that English sense (its definition, part of speech and
labels). Identical definitions embed identically, so such a sense shares the English sense's vector: an English
word and its translations meet exactly, and the translated word inherits a full description instead of a bare
gloss. Only words already in the other language's lexicon gain senses, so no translation invents a word.
"""

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from revdict.pack import Lexicon, Sense

Translation = tuple[str, str, str]  # (English word, English definition, translated word)


def read_translations(path: Path, lang: str) -> Iterator[Translation]:
    """
    :param path: kaikki.org JSONL extract of English Wiktionary.
    :param lang: Language code of the translations to keep.
    :returns: Each translation into ``lang`` whose English sense is known, in file order.
    """
    marker = f'"code": "{lang}"'
    with path.open(encoding="utf-8") as file:
        for line in file:
            if marker in line:  # skips parsing the ~95% of entries without such translations
                yield from _translations(json.loads(line), lang)


def add_translations(lexicon: Lexicon, english: Lexicon, translations: Iterable[Translation]) -> tuple[Lexicon, int]:
    """
    :param lexicon: Lexicon of the translations' language.
    :param english: English lexicon; translations of senses it dropped are skipped.
    :param translations: E.g. from :func:`read_translations`.
    :returns: The lexicon with each term's translated senses after its own (duplicates skipped), and how many
        senses were added.
    """
    english_senses: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {}  # (word, definition) -> (pos, tags)
    for sense in english.senses:
        key = (english.terms[sense.term].text, english.definitions[sense.definition])
        english_senses.setdefault(key, (sense.pos, sense.tags))
    term_index = {term.text: i for i, term in enumerate(lexicon.terms)}
    definitions = list(lexicon.definitions)
    definition_index = {text: i for i, text in enumerate(definitions)}
    seen = {(sense.term, sense.definition) for sense in lexicon.senses}

    added: dict[int, list[Sense]] = defaultdict(list)
    for word, definition, target in translations:
        found, term = english_senses.get((word, definition)), term_index.get(target)
        if found is None or term is None:
            continue
        if definition not in definition_index:
            definition_index[definition] = len(definitions)
            definitions.append(definition)
        if (term, definition_index[definition]) not in seen:
            seen.add((term, definition_index[definition]))
            added[term].append(Sense(term, definition_index[definition], *found))

    own: dict[int, list[Sense]] = defaultdict(list)
    for sense in lexicon.senses:
        own[sense.term].append(sense)
    senses = [sense for term in range(len(lexicon.terms)) for sense in (*own[term], *added[term])]
    return Lexicon(lexicon.terms, definitions, senses, lexicon.spellings), sum(map(len, added.values()))


def _translations(entry: dict[str, Any], lang: str) -> Iterator[Translation]:
    senses = [sense for sense in entry.get("senses", ()) if sense.get("glosses")]
    definitions = [" ".join(sense["glosses"][-1].split()) for sense in senses]  # as the lexicon stores them
    for sense, definition in zip(senses, definitions, strict=True):
        for translation in sense.get("translations", ()):
            if (word := _word(translation, lang)) is not None:
                yield entry["word"], definition, word
    for translation in entry.get("translations", ()):  # older layout: the sense is kaikki's best guess
        scores = [int(score) for score in translation.get("_dis1", "").split()]
        if (
            (word := _word(translation, lang)) is not None
            and scores
            and len(scores) == len(definitions)
            and max(scores) > 0
        ):
            yield entry["word"], definitions[scores.index(max(scores))], word


def _word(translation: dict[str, Any], lang: str) -> str | None:
    if (translation.get("code") or translation.get("lang_code")) != lang:
        return None
    word = " ".join(re.sub(r"\([^)]*\)", "", translation.get("word", "")).split())  # "cras (disused)" -> "cras"
    return word or None
