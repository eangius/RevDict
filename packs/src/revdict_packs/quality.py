"""
ABOUT: End-to-end accuracy of built packs, measured through ``revdict.Engine`` at its default settings, against
references independent of each pack:

- reverse: English descriptions of a word (Hill et al. 2016); in another language, any translation of the word
  (from English Wiktionary's translation tables) counts.
- spell: misspellings Wiktionary tags as such (the builder drops them from packs) → the word they misspell.
- translate: English word senses whose translation tables list words of the pack's language, held out: their
  translated senses are removed from a copy of the pack before measuring, so the tables can't answer for them.
"""

import json
import random
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import revdict
from revdict import storage
from revdict.pack import Lexicon
from revdict_packs.evaluate import Cases
from revdict_packs.translations import Translation

SAMPLE = 1_000  # cases per task, drawn with a fixed seed
Metrics = dict[str, float]  # "cases", "acc@1", "acc@10"
Ranked = tuple[list[str], set[str]]  # (answers, best first; correct answers)
HeldOut = dict[tuple[str, int], set[str]]  # (English word, its sense index) -> translations


def accuracy(ranked: Iterable[Ranked]) -> Metrics:
    """:returns: Share of cases with a correct answer first, and within the first 10."""
    rows = list(ranked)
    count = max(len(rows), 1)
    return {
        "cases": len(rows),
        "acc@1": sum(bool(answers) and answers[0] in gold for answers, gold in rows) / count,
        "acc@10": sum(bool(gold & set(answers[:10])) for answers, gold in rows) / count,
    }


def read_misspellings(path: Path) -> Iterator[tuple[str, str]]:
    """
    :param path: kaikki.org JSONL extract of a language.
    :returns: ``(misspelling, intended word)`` for each sense Wiktionary tags as a misspelling.
    """
    with path.open(encoding="utf-8") as file:
        for line in file:
            if '"misspelling"' in line:
                entry = json.loads(line)
                for sense in entry.get("senses", ()):
                    if "misspelling" in sense.get("tags", ()):
                        for base in (*sense.get("alt_of", ()), *sense.get("form_of", ())):
                            if base.get("word"):
                                yield entry["word"], base["word"]


def hold_out(translations: Iterable[Translation], english: Lexicon, terms: set[str]) -> HeldOut:
    """
    :param translations: Translations into the pack's language.
    :param english: English lexicon, to number each word's senses as ``Engine`` does.
    :param terms: The pack's terms; translations into other words can't be found, so they don't count.
    :returns: :data:`SAMPLE` English word senses (fixed seed) with the pack terms translating them.
    """
    sense_of: dict[tuple[str, str], int] = {}
    numbered: dict[int, int] = defaultdict(int)
    for sense in english.senses:
        key = (english.terms[sense.term].text, english.definitions[sense.definition])
        sense_of.setdefault(key, numbered[sense.term])
        numbered[sense.term] += 1
    gold: HeldOut = defaultdict(set)
    for word, definition, target in translations:
        if (word, definition) in sense_of and target in terms:
            gold[(word, sense_of[(word, definition)])].add(target)
    keys = sorted(gold)
    return {key: gold[key] for key in random.Random(0).sample(keys, min(SAMPLE, len(keys)))}


def without(lexicon: Lexicon, english: Lexicon, held_out: HeldOut) -> Lexicon:
    """:returns: The lexicon without the senses that translate the held-out English senses."""
    definitions = defaultdict(list)  # English term text -> its definitions, in sense order
    for sense in english.senses:
        definitions[english.terms[sense.term].text].append(english.definitions[sense.definition])
    removed = {(target, definitions[word][index]) for (word, index), targets in held_out.items() for target in targets}
    senses = [
        sense
        for sense in lexicon.senses
        if (lexicon.terms[sense.term].text, lexicon.definitions[sense.definition]) not in removed
    ]
    return Lexicon(lexicon.terms, lexicon.definitions, senses, lexicon.spellings)


def measure(
    lang: str,
    packs: dict[str, Path],
    model: Path,
    terms: set[str],
    cases: Cases,
    translations: list[Translation],
    misspellings: list[tuple[str, str]],
    held_out: HeldOut,
    held_out_pack: Path | None,
) -> dict[str, Metrics]:
    """
    :param lang: Language measured.
    :param packs: Pack folders by language: ``lang`` and ``"en"``.
    :param model: Embedding model folder.
    :param terms: ``lang``'s terms; answers outside them can't be found, so those cases are skipped.
    :param cases: English descriptions → English word, by set name.
    :param translations: Translations into ``lang`` (unused for English).
    :param misspellings: ``(misspelling, word)`` of ``lang``.
    :param held_out: English senses whose translations are left out of ``held_out_pack``.
    :param held_out_pack: ``lang``'s pack without those translations; ``None`` skips the translate task.
    :returns: Metrics by task (``reverse-<set>``, ``spell``, ``translate``).
    """
    results: dict[str, Metrics] = {}
    with _engine(packs, model) as engine:
        translated: dict[str, set[str]] = defaultdict(set)  # English word -> its translations, any sense
        for word, _, target in translations:
            translated[word].add(target)
        for name, pairs in cases.items():
            ranked = [
                ([m.term for m in engine.reverse(text, output_lang=lang, limit=10).matches], answers)
                for text, word in pairs
                if (answers := ({word} if lang == "en" else translated[word]) & terms)
            ]
            results[f"reverse-{name}"] = accuracy(ranked)
        sample = [(m, w) for m, w in sorted(set(misspellings)) if w in terms and m not in terms]
        sample = random.Random(0).sample(sample, min(SAMPLE, len(sample)))
        results["spell"] = accuracy(([s.term for s in engine.spell(m, input_lang=lang)], {w}) for m, w in sample)
    if held_out_pack is not None:
        with _engine({**packs, lang: held_out_pack}, model) as engine:
            results["translate"] = accuracy(
                (
                    [m.term for m in engine.translate(word, input_lang="en", output_lang=lang, sense=index)[0].matches],
                    gold,
                )
                for (word, index), gold in sorted(held_out.items())
            )
    return results


def table(results: dict[str, dict[str, Metrics]]) -> str:
    """:returns: One row per language and task: cases, acc@1, acc@10."""
    lines = [f"{'lang':5} {'task':16} {'cases':>6} {'acc@1':>6} {'acc@10':>6}"]
    for lang, tasks in results.items():
        for task, metrics in tasks.items():
            lines.append(
                f"{lang:5} {task:16} {metrics['cases']:>6.0f} {metrics['acc@1']:>6.3f} {metrics['acc@10']:>6.3f}"
            )
    return "\n".join(lines)


@contextmanager
def _engine(packs: dict[str, Path], model: Path) -> Iterator[revdict.Engine]:
    """An offline engine over the given packs and model, linked into a temporary data folder."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        links = [(storage.pack_dir(root, lang), pack) for lang, pack in packs.items()]
        for link, target in [*links, (storage.model_dir(root), model)]:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target.resolve(), target_is_directory=True)
        with revdict.Engine(data_dir=root, offline=True) as engine:
            yield engine
