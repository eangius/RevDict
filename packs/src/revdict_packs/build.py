"""
ABOUT: Pack build pipeline for one language: lexicon → embeddings → eval → pack.
Each step caches its output in the build directory, so steps can be re-run or resumed independently.
A sample build (random terms plus anchor words) exercises the whole pipeline in minutes instead of hours.
"""

import json
import random
import shutil
import tomllib
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt

from revdict import storage
from revdict.embed import MODEL_FILES, MODEL_ID, MODEL_REPO, MODEL_REVISION, MODEL_SLUG, Embedder
from revdict.pack import Lexicon, Manifest, Sense, write_pack
from revdict_packs import BUILD_DIR, DOWNLOADS_DIR, PACKS_DIR, log
from revdict_packs.embeddings import embed_all
from revdict_packs.evaluate import EVAL_SETS, Cases, Results, evaluate, summary
from revdict_packs.files import atomic, fetch
from revdict_packs.lexicon import build_lexicon, read_entries


@dataclass(frozen=True)
class PackConfig:
    """Per-language build settings, kept as data in ``packs/langs/<lang>/pack.toml``.

    :param source: URL of the kaikki.org Wiktionary extract.
    :param probes: Words every sample build keeps, so the language's acceptance tests can find them.
    :param eval: Name of the evaluation set (one of :data:`EVAL_SETS`), or ``None`` if the language has none.
    """

    source: str
    probes: tuple[str, ...] = ()
    eval: str | None = None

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
        config = cls(source=data["source"], probes=tuple(data.get("probes", ())), eval=data.get("eval"))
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
        :param sample: Number of random terms to keep, plus the config's probes and evaluation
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
            anchors = {*self.config.probes, *self._eval_targets()}
            lexicon = _sample(full.lexicon(), self.sample, anchors)
            sources = full.sources()
        else:
            url = self.config.source
            source = DOWNLOADS_DIR / url.rsplit("/", 1)[-1]
            digest = fetch(url, source)
            lexicon = build_lexicon(read_entries(source), self.lang)
            sources = {
                "wiktionary": f"{url} sha256:{digest}",
                "wordfreq": f"wordfreq {version('wordfreq')}",
            }
        with atomic(self.directory / "sources.json") as partial:  # before the lexicon, whose presence marks done
            partial.write_text(json.dumps(sources, indent=2) + "\n")
        with atomic(path) as partial:
            lexicon.save(partial)
        log.info(
            "lexicon: %s terms · %s definitions · %s senses · %s spellings",
            *(f"{len(rows):,}" for rows in (lexicon.terms, lexicon.definitions, lexicon.senses, lexicon.spellings)),
        )
        return lexicon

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
            cache = BUILD_DIR / "cache" / MODEL_SLUG
            vectors = embed_all(self.lexicon().definitions, Embedder(_model()).documents, cache)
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
        embedder = Embedder(_model())
        queries = {name: np.stack([embedder.query(text) for text, _ in c]) for name, c in cases.items()}
        results = evaluate(self.lexicon(), np.asarray(self.embeddings(), np.float32), queries, cases)
        (self.directory / "eval.json").write_text(json.dumps(results, indent=2) + "\n")
        log.info("eval:\n%s", summary(results))  # one record, so the table's columns stay aligned
        return results

    def assemble(self) -> Manifest:
        """Write the distributable pack into ``<build directory>/pack``, building missing steps first.

        Always rewritten (not cached), applying the reduction currently set in :mod:`revdict.pack`.

        :returns: The manifest written with the pack.
        """
        vectors = np.asarray(self.embeddings(), np.float32)
        return write_pack(
            self.directory / "pack", self.lexicon(), vectors, lang=self.lang, model=MODEL_ID, sources=self.sources()
        )

    def install(self, data_dir: Path | None = None) -> Path:
        """Copy the built pack and the embedding model into a revdict data folder, where ``revdict.Engine`` finds
        them. Stands in for downloading until packs are released. Assembles the pack first if missing.

        :param data_dir: Target data folder; ``None`` resolves it as ``revdict.Engine`` does (``$REVDICT_HOME``,
            else the per-user data folder).
        :returns: The installed pack's folder. A sample build installs under the plain language code.
        """
        root = storage.root(data_dir)
        pack = self.directory / "pack"
        if not (pack / "manifest.json").exists():
            self.assemble()
        model = storage.model_dir(root)
        model.mkdir(parents=True, exist_ok=True)
        for file in (Path(name).name for name in MODEL_FILES):
            shutil.copy2(_model() / file, model / file)
        target = storage.pack_dir(root, self.lang)
        staged = target.with_name(f"{target.name}.partial")  # swap in whole, so Engine never sees a half copy
        shutil.rmtree(staged, ignore_errors=True)
        shutil.copytree(pack, staged)
        shutil.rmtree(target, ignore_errors=True)
        staged.rename(target)
        log.info("installed %s and the model into %s", pack, root)
        return target

    def _eval_cases(self) -> Cases:
        if self.config.eval is None:
            raise ValueError(f"{self.lang}: no eval set in pack.toml")
        return EVAL_SETS[self.config.eval]()

    def _eval_targets(self) -> set[str]:
        if self.config.eval is None:
            return set()
        return {word for cases in self._eval_cases().values() for _, word in cases}


def _model() -> Path:
    """Download (once) the pinned embedding model; returns the directory :class:`Embedder` expects."""
    for file, sha256 in MODEL_FILES.items():
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{file}"
        fetch(url, DOWNLOADS_DIR / Path(file).name, sha256)
    return DOWNLOADS_DIR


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
