"""
ABOUT: Pack build pipeline for one language: lexicon → embeddings → eval → pack.
Each step caches its output in the build directory, so steps can be re-run or resumed independently.
A sample build (random terms plus anchor words) exercises the whole pipeline in minutes instead of hours.
"""

import json
import random
import shutil
import tempfile
import tomllib
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt

from revdict import installer, storage
from revdict.embed import MODEL_DIMS, MODEL_ID, MODEL_SLUG, Embedder
from revdict.pack import MANIFEST, Lexicon, Manifest, Sense, write_pack
from revdict.registry import INDEX_TAG, Index, Release, write_archive
from revdict_packs import BUILD_DIR, DOWNLOADS_DIR, PACKS_DIR, log
from revdict_packs.embeddings import embed_all
from revdict_packs.evaluate import EVAL_SETS, Cases, Results, evaluate, summary
from revdict_packs.files import atomic, fetch
from revdict_packs.glosses import anchor
from revdict_packs.lexicon import build_lexicon, read_entries
from revdict_packs.model import model_folder
from revdict_packs.quality import HeldOut, Metrics, hold_out, measure, read_misspellings, table, without
from revdict_packs.translations import Translation, add_translations, read_translations

Pair = tuple[str, str]


@dataclass(frozen=True)
class Examples:
    """Known answers the acceptance tests (``packs/tests/test_acceptance.py``) check on a built pack, from the
    ``[examples]`` table of ``pack.toml``. Sample builds keep the words they need.

    :param inflections: ``(spelling, base term)``: the spelling's entry is, or names, the base term.
    :param misspellings: ``(misspelling, word)``: the misspelling is unknown and its first suggestion is the word.
    :param synonyms: ``(term, word)``: the word is among the 10 most similar to the term's first sense.
    :param descriptions: ``(description, word)``: a reverse lookup of the description has the word in its top 10.
    :param translations: ``(English term, word)``: the word is among the 10 of this language most similar to the
        English term's first sense. The English term must be one of English's example words.
    """

    inflections: tuple[Pair, ...] = ()
    misspellings: tuple[Pair, ...] = ()
    synonyms: tuple[Pair, ...] = ()
    descriptions: tuple[Pair, ...] = ()
    translations: tuple[Pair, ...] = ()

    def words(self) -> set[str]:
        """:returns: The terms of this language the examples need in a pack."""
        answers = (*self.inflections, *self.misspellings, *self.descriptions, *self.translations)
        return {word for _, word in answers} | {word for pair in self.synonyms for word in pair}


@dataclass(frozen=True)
class PackConfig:
    """Per-language build settings, kept as data in ``packs/langs/<lang>/pack.toml``.

    :param source: URL of the kaikki.org Wiktionary extract.
    :param examples: Known answers for the acceptance tests; sample builds keep their words.
    :param eval: Name of the evaluation set (one of :data:`EVAL_SETS`), or ``None`` if the language has none.
    :param gloss_language: Language whose words the definitions are glosses in (``"en"`` for non-English
        packs), which needs that language's full build: terms gain the senses whose translation tables list them
        (see :mod:`.translations`), and glosses naming one of its terms are anchored to that term's meaning (see
        :mod:`.glosses`). ``None`` when definitions are full descriptions.
    :param version: Version of the released pack: one counter, bumped for any released change of data or format.
    """

    source: str
    examples: Examples = Examples()
    eval: str | None = None
    gloss_language: str | None = None
    version: int = 1

    @staticmethod
    def languages() -> tuple[str, ...]:
        """
        :returns: Codes of the languages that have a ``pack.toml``, sorted.
        """
        return tuple(sorted(config.parent.name for config in (PACKS_DIR / "langs").glob("*/pack.toml")))

    @classmethod
    def load(cls, lang: str) -> Self:
        """
        :param lang: Language code.
        :returns: The language's config.
        :raises FileNotFoundError: If the language has no ``pack.toml``.
        :raises ValueError: If ``eval`` names an unknown evaluation set.
        """
        data = tomllib.loads((PACKS_DIR / "langs" / lang / "pack.toml").read_text())
        config = cls(
            source=data["source"],
            examples=Examples(**{kind: tuple(map(tuple, pairs)) for kind, pairs in data.get("examples", {}).items()}),
            eval=data.get("eval"),
            gloss_language=data.get("gloss_language"),
            version=data.get("version", 1),
        )
        if config.eval is not None and config.eval not in EVAL_SETS:
            raise ValueError(f"{lang}: unknown eval set {config.eval!r}, expected one of {sorted(EVAL_SETS)}")
        return config


class Build:
    """Pack build of one language, with each step's output cached in its own build directory.

    Steps are lazy and resumable: each one returns its cached output when present, else builds the
    steps it depends on first. A sample build takes its terms from the full build's lexicon, so it
    triggers the full lexicon step (but not the full embedding step).
    """

    def __init__(self, lang: str, sample: int | None = None) -> None:
        """
        :param lang: Language code; its config must exist at ``packs/langs/<lang>/pack.toml``.
        :param sample: Number of random terms to keep, plus the config's example words and evaluation
            target words; ``None`` or ``0`` builds the full language.
        :raises FileNotFoundError: If the language has no ``pack.toml``.
        :raises ValueError: If the config names an unknown evaluation set.
        """
        self.lang = lang
        self.sample = sample
        self.config = PackConfig.load(lang)
        self.directory = BUILD_DIR / (f"{lang}-sample{sample}" if sample else lang)

    def lexicon(self) -> Lexicon:
        """Load or build the lexicon (terms, definitions, senses, spellings) and record its sources.

        A full build downloads the Wiktionary extract named in ``pack.toml``; a sample build
        subsamples the full lexicon deterministically (fixed seed).

        :returns: The lexicon, also saved as ``lexicon.sqlite`` with ``sources.json`` alongside.
        :raises ValueError: If the evaluation set's download sha256 mismatches (sample builds).
        """
        path = self.directory / "lexicon.sqlite"
        if path.exists():
            return Lexicon.load(path)
        if self.sample:
            full = Build(self.lang)
            anchors = self.config.examples.words() | self._eval_targets()
            lexicon = _sample(full.lexicon(), self.sample, anchors)
            sources = full.sources()
        else:
            source, digest = self.download()
            lexicon = build_lexicon(read_entries(source), self.lang)
            sources = {
                "wiktionary": f"{self.config.source} sha256:{digest}",
                "wordfreq": f"wordfreq {version('wordfreq')}",
            }
            if self.config.gloss_language is not None:
                english = Build(self.config.gloss_language)
                english_source, english_digest = english.download()
                translations = read_translations(english_source, self.lang)
                lexicon, added = add_translations(lexicon, english.lexicon(), translations)
                sources["translations"] = f"{english.config.source} sha256:{english_digest}"
                log.info("translation tables: %s senses added", f"{added:,}")
        with atomic(self.directory / "sources.json") as partial:  # before the lexicon, whose presence marks done
            partial.write_text(json.dumps(sources, indent=2) + "\n")
        with atomic(path) as partial:
            lexicon.save(partial)
        log.info(
            "lexicon: %s terms · %s definitions · %s senses · %s spellings",
            *(f"{len(rows):,}" for rows in (lexicon.terms, lexicon.definitions, lexicon.senses, lexicon.spellings)),
        )
        return lexicon

    def download(self) -> tuple[Path, str]:
        """:returns: The language's Wiktionary extract, downloaded if missing, and its sha256."""
        source = DOWNLOADS_DIR / self.config.source.rsplit("/", 1)[-1]
        return source, fetch(self.config.source, source)

    def sources(self) -> dict[str, str]:
        """Provenance of the lexicon's inputs, for the pack manifest.

        :returns: Source name → identifier (URL with sha256, or library version).
        :raises FileNotFoundError: If :meth:`lexicon` has not been built yet.
        """
        return dict(json.loads((self.directory / "sources.json").read_text()))

    def embeddings(self) -> npt.NDArray[np.float16]:
        """Load or compute the immutable intermediate: one full-length float16 vector per definition.

        Downloads the pinned model if missing. Embedding chunks are cached per model under
        ``build/cache`` by content hash, so an interrupted run resumes where it stopped.

        :returns: Read-only memory-mapped array of shape ``(definitions, model dims)``, row-aligned
            with :attr:`Lexicon.definitions`.
        :raises ValueError: If a model file's sha256 mismatches.
        """
        path = self.directory / "embeddings.npy"
        if not path.exists():
            texts = self.lexicon().definitions
            donor = Build(self.config.gloss_language) if self.config.gloss_language else None
            known = {text: row for row, text in enumerate(donor.lexicon().definitions)} if donor else {}
            own = [text for text in texts if text not in known]  # identical texts embed identically: reuse them
            embedder = Embedder(model_folder(), low_memory=False)  # same vectors as the default, faster
            computed = embed_all(own, embedder.documents, BUILD_DIR / "cache" / MODEL_SLUG)
            vectors = np.empty((len(texts), MODEL_DIMS), np.float16)
            reused = [row for row, text in enumerate(texts) if text in known]
            if donor is not None and reused:
                vectors[reused] = donor.embeddings()[[known[texts[row]] for row in reused]]
            vectors[[row for row, text in enumerate(texts) if text not in known]] = computed.reshape(-1, MODEL_DIMS)
            log.info("embeddings: %s reused, %s computed", f"{len(reused):,}", f"{len(own):,}")
            with atomic(path) as partial:
                np.save(partial, vectors)
        mapped: npt.NDArray[np.float16] = np.load(path, mmap_mode="r")
        return mapped

    def evaluate(self) -> Results:
        """Score each candidate vector reduction on the language's evaluation set.

        Always recomputed (not cached); writes ``eval.json`` and logs a summary table.

        :returns: Reduction variant → test set → metric (``acc@1``, ``acc@10``, ``acc@100``,
            ``median_rank``, ``coverage``).
        :raises ValueError: If the config names no evaluation set, or a download's sha256 mismatches.
        """
        cases = self._eval_cases()
        embedder = Embedder(model_folder(), low_memory=False)
        queries = {name: np.stack([embedder.query(text) for text, _ in c]) for name, c in cases.items()}
        results = evaluate(self.lexicon(), self.vectors(), queries, cases)
        (self.directory / "eval.json").write_text(json.dumps(results, indent=2) + "\n")
        log.info("eval:\n%s", summary(results))  # one record, so the table's columns stay aligned
        return results

    def quality(self) -> dict[str, Metrics]:
        """Measure the pack end to end through ``revdict.Engine`` (see :mod:`.quality`), against the English
        build: descriptions and translation tables are English. Always recomputed; writes ``quality.json`` and
        logs a table. Builds missing steps first, of this language and of English.

        :returns: Metrics by task.
        """
        english = Build("en", self.sample)
        lexicon = self.lexicon()
        terms = {term.text for term in lexicon.terms}
        misspellings = list(read_misspellings(self.download()[0]))
        translations: list[Translation] = []
        held_out: HeldOut = {}
        with tempfile.TemporaryDirectory() as folder:
            held_out_pack = None
            if self.lang != english.lang:
                translations = list(read_translations(english.download()[0], self.lang))
                held_out = hold_out(translations, english.lexicon(), terms)
                held_out_pack = Path(folder) / "pack"
                kept = without(lexicon, english.lexicon(), held_out)
                write_pack(held_out_pack, kept, self.vectors(), lang=self.lang, model=MODEL_ID, sources=self.sources())
            packs = {"en": english._assembled(), self.lang: self._assembled()}
            cases = EVAL_SETS["hill2016"]()
            results = measure(
                self.lang, packs, model_folder(), terms, cases, translations, misspellings, held_out, held_out_pack
            )
        with atomic(self.directory / "quality.json") as partial:
            partial.write_text(json.dumps(results, indent=2) + "\n")
        log.info("quality:\n%s", table({self.lang: results}))
        return results

    def assemble(self) -> Manifest:
        """Write the distributable pack into ``<build directory>/pack``, building missing steps first.

        Always rewritten (not cached), applying the reduction currently set in :mod:`revdict.pack`.

        :returns: The manifest written with the pack.
        """
        return write_pack(
            self.directory / "pack",
            self.lexicon(),
            self.vectors(),
            lang=self.lang,
            model=MODEL_ID,
            sources=self.sources(),
        )

    def vectors(self) -> npt.NDArray[np.float32]:
        """Definition vectors the pack is derived from: the embeddings, with glosses anchored if the config says so.

        :returns: One full-length row per definition.
        """
        embeddings = np.asarray(self.embeddings(), np.float32)
        if self.config.gloss_language is None:
            return embeddings
        source = Build(self.config.gloss_language)  # the full build: glosses may name any of its terms
        vectors, count = anchor(self.lexicon(), embeddings, source.lexicon(), source.embeddings())
        log.info("anchored %s of %s glosses to %s meanings", f"{count:,}", f"{len(vectors):,}", source.lang)
        return vectors

    def install(self, data_dir: Path | None = None) -> Path:
        """Copy the built pack and the embedding model into a revdict data folder, where ``revdict.Engine`` finds
        them. Stands in for downloading until packs are released. Assembles the pack first if missing.

        :param data_dir: Target data folder; ``None`` resolves it as ``revdict.Engine`` does (``$REVDICT_HOME``,
            else the per-user data folder).
        :returns: The installed pack's folder. A sample build installs under the plain language code.
        """
        root = storage.root(data_dir)
        pack, target = self._assembled(), storage.pack_dir(root, self.lang)
        for source, destination in ((model_folder(), storage.model_dir(root)), (pack, target)):
            with installer.staging(destination) as staged:  # swapped in whole: Engine never sees a half copy
                shutil.copytree(source, staged)
        log.info("installed %s and the model into %s", pack, root)
        return target

    def release(self) -> Release:
        """Package the built pack as release assets in ``build/release``: its archive, the archive's ``.sha256``,
        and ``index.json``: the published registry plus the other languages released here before, with this pack
        added. Assembles the pack first if missing.
        Uploading stays manual; the commands are logged.

        :returns: The pack's registry entry.
        :raises ValueError: For sample builds, or if this version is already published with other content or
            is older than the published one.
        """
        if self.sample:
            raise ValueError("sample builds are not released")
        pack = self._assembled()
        directory = BUILD_DIR / "release"
        entry = write_archive(pack, directory, self.config.version)
        index = installer.published_index()
        if (local := directory / "index.json").exists():  # other languages released here, maybe not yet published
            for other in Index.loads(local.read_text()).entries:
                if other.lang != self.lang:
                    index = index.add(other)
        index = index.add(entry)
        with atomic(local) as partial:
            partial.write_text(index.dumps())
        archive, tag = directory / Release.archive_name(self.lang, entry.version), Release.tag(self.lang, entry.version)
        log.info(
            "released %s (%.0f MB); publish the pack first, then the index:\n"
            "  gh release create %s --prerelease --title %s --notes 'CC BY-SA 4.0, see ATTRIBUTION inside.' %s %s\n"
            "  gh release upload %s %s --clobber   # first time: gh release create %s --prerelease <same file>",
            archive,
            entry.size / 1e6,
            tag,
            tag,
            archive,
            archive.with_name(f"{archive.name}.sha256"),
            INDEX_TAG,
            local,
            INDEX_TAG,
        )
        return entry

    def _assembled(self) -> Path:
        pack = self.directory / "pack"
        if not (pack / MANIFEST).exists():
            self.assemble()
        return pack

    def _eval_cases(self) -> Cases:
        if self.config.eval is None:
            raise ValueError(f"{self.lang}: no eval set in pack.toml")
        return EVAL_SETS[self.config.eval]()

    def _eval_targets(self) -> set[str]:
        if self.config.eval is None:
            return set()
        return {word for cases in self._eval_cases().values() for _, word in cases}


def _sample(lexicon: Lexicon, size: int, anchors: set[str]) -> Lexicon:
    """`size` random terms (fixed seed) plus anchors, re-indexed into a self-contained lexicon."""
    keep = {i for i, term in enumerate(lexicon.terms) if term.text in anchors}
    keep |= set(random.Random(0).sample(range(len(lexicon.terms)), min(size, len(lexicon.terms))))
    kept = sorted(keep)  # preserves term order, so terms stay sorted and senses stay grouped
    term_index = {old: new for new, old in enumerate(kept)}
    definition_index: dict[int, int] = {}
    senses = []
    for sense in lexicon.senses:
        if sense.term in term_index:
            definition = definition_index.setdefault(sense.definition, len(definition_index))
            senses.append(Sense(term_index[sense.term], definition, sense.pos, sense.tags))
    return Lexicon(
        terms=[lexicon.terms[old] for old in kept],
        definitions=[lexicon.definitions[old] for old in definition_index],
        senses=senses,
        spellings=[(form, term_index[term]) for form, term in lexicon.spellings if term in term_index],
    )
