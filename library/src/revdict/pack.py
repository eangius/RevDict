"""Language-pack format: the on-disk contract between the pack builder and the library. All pack SQL lives here.

A pack is a directory holding:
    manifest.json    provenance, counts, dims, per-file sha256
    lexicon.sqlite   terms, deduplicated definitions, senses, spelling-only forms
    vectors.npy      int8 [definitions, dims], one row per definition
    prefix.npy       float16 [definitions, PREFIX_DIMS], shortlist stage of the two-stage search
"""

import hashlib
import json
import sqlite3
import weakref
from collections.abc import Iterator
from contextlib import closing
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np
import numpy.typing as npt

from revdict.errors import PackError

FORMAT_VERSION = 1
DIMS = 512  # truncated, int8: English acc@10 within .01 of the full 1024-d float vectors
PREFIX_DIMS = 64
MANIFEST = "manifest.json"  # a pack's first-read file; its presence marks an installed pack

Floats = npt.NDArray[np.float32]
Ints = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Term:
    """A word or phrase: its spelling, wordfreq frequency (share of all words), and pronunciation if known."""

    text: str
    frequency: float
    ipa: str | None = None


@dataclass(frozen=True)
class Sense:
    """One meaning of a term, by index: which term, which (shared, deduplicated) definition, part of speech, tags."""

    term: int  # index into Lexicon.terms
    definition: int  # index into Lexicon.definitions, i.e. the vector row
    pos: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Lexicon:
    """Text side of a pack. Terms are unique and sorted; senses are grouped by term."""

    terms: list[Term]
    definitions: list[str]
    senses: list[Sense]
    spellings: list[tuple[str, int]]  # (inflected or variant form, base term index)

    def save(self, path: Path) -> None:
        path.unlink(missing_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(_SCHEMA)
            db.executemany(
                "INSERT INTO terms VALUES (?, ?, ?, ?)",
                ((i, t.text, t.frequency, t.ipa) for i, t in enumerate(self.terms)),
            )
            db.executemany("INSERT INTO definitions VALUES (?, ?)", enumerate(self.definitions))
            db.executemany(
                "INSERT INTO senses VALUES (?, ?, ?, ?)",
                ((s.term, s.definition, s.pos, ",".join(s.tags)) for s in self.senses),
            )
            db.executemany("INSERT INTO spellings VALUES (?, ?)", self.spellings)
        with closing(sqlite3.connect(path)) as db:
            db.execute("VACUUM")  # compact rewrite: same content gives same bytes, so stable checksums

    @classmethod
    def load(cls, path: Path) -> Self:
        with closing(_read_only(path)) as db:
            return cls(
                terms=[Term(*row) for row in db.execute("SELECT text, frequency, ipa FROM terms ORDER BY id")],
                definitions=[row[0] for row in db.execute("SELECT text FROM definitions ORDER BY id")],
                senses=[
                    Sense(term, definition, pos, _split_tags(tags))
                    for term, definition, pos, tags in db.execute("SELECT * FROM senses ORDER BY term, rowid")
                ],
                spellings=list(db.execute("SELECT form, term FROM spellings ORDER BY rowid")),
            )


@dataclass(frozen=True)
class Manifest:
    """What a pack is and how it was made; saved as ``manifest.json`` and read before anything else."""

    lang: str
    model: str
    dims: int
    counts: dict[str, int]
    sources: dict[str, str]  # name -> "url sha256", for reproducibility and attribution
    files: dict[str, str]  # file name -> sha256
    license: str = "CC-BY-SA-4.0"
    attribution: str = "Definitions: Wiktionary (wiktionary.org) via kaikki.org. Frequencies: wordfreq."
    prefix_dims: int = PREFIX_DIMS
    format_version: int = FORMAT_VERSION

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self:
        data = json.loads(path.read_text())
        if data.get("format_version") != FORMAT_VERSION:
            raise PackError(f"{path}: format version {data.get('format_version')}, expected {FORMAT_VERSION}")
        return cls(**data)


def truncate(vectors: Floats, dims: int) -> Floats:
    """Matryoshka reduction: keep the first `dims` values and re-normalise."""
    cut = np.asarray(vectors, dtype=np.float32)[..., :dims]
    norms = np.linalg.norm(cut, axis=-1, keepdims=True)
    return (cut / np.where(norms == 0, 1, norms)).astype(np.float32, copy=False)


def quantize(vectors: Floats) -> npt.NDArray[np.int8]:
    """Per-row symmetric int8. Scales are dropped: search re-normalises, so cosine is unaffected."""
    peak = np.abs(vectors).max(axis=-1, keepdims=True)
    return np.round(vectors / np.where(peak == 0, 1, peak) * 127).astype(np.int8)


def write_pack(
    directory: Path, lexicon: Lexicon, vectors: Floats, *, lang: str, model: str, sources: dict[str, str]
) -> Manifest:
    """Write a pack from a lexicon and its full-length definition vectors (one row per definition)."""
    if len(vectors) != len(lexicon.definitions):
        raise ValueError(f"{len(vectors)} vectors for {len(lexicon.definitions)} definitions")
    directory.mkdir(parents=True, exist_ok=True)
    lexicon.save(directory / _LEXICON)
    np.save(directory / _VECTORS, quantize(truncate(vectors, DIMS)))
    np.save(directory / _PREFIX, truncate(vectors, PREFIX_DIMS).astype(np.float16))
    manifest = Manifest(
        lang=lang,
        model=model,
        dims=DIMS,
        counts={
            "terms": len(lexicon.terms),
            "definitions": len(lexicon.definitions),
            "senses": len(lexicon.senses),
            "spellings": len(lexicon.spellings),
        },
        sources=sources,
        files={name: _sha256(directory / name) for name in (_LEXICON, _VECTORS, _PREFIX)},
    )
    manifest.save(directory / MANIFEST)
    return manifest


class Pack:
    """
    Read-only view of a pack on disk. Vectors are memory-mapped on first use, not loaded, and unmapped on
    :meth:`close`: Windows can't move or delete a folder while a file in it is mapped.
    """

    def __init__(self, directory: Path, *, lang: str | None = None, model: str | None = None) -> None:
        """
        :param directory: Pack folder.
        :param lang: Expected language, if any.
        :param model: Expected embedding model id, if any: vectors from another model would be silently wrong.
        :raises PackError: If there is no pack, or it is for another language or model.
        """
        if not (directory / MANIFEST).is_file():
            raise PackError(f"no pack at {directory}")
        self.directory = directory
        self.manifest = Manifest.load(directory / MANIFEST)  # checked before anything else is opened
        actual = (self.manifest.lang, self.manifest.model)
        expected = (lang or actual[0], model or actual[1])
        if expected != actual:
            raise PackError(f"{directory}: pack is for {actual[0]!r} with model {actual[1]!r}; expected {expected}")
        self.db = _read_only(directory / _LEXICON)
        self._close_db = weakref.finalize(self, self.db.close)  # on garbage collection or exit, if not closed first

    @cached_property
    def vectors(self) -> npt.NDArray[np.int8]:
        """int8 ``[definitions, dims]``, one row per definition."""
        mapped: npt.NDArray[np.int8] = np.load(self.directory / _VECTORS, mmap_mode="r")
        return mapped

    @cached_property
    def prefix(self) -> npt.NDArray[np.float16]:
        """float16 ``[definitions, prefix dims]``, the shortlist stage of the two-stage search."""
        mapped: npt.NDArray[np.float16] = np.load(self.directory / _PREFIX, mmap_mode="r")
        return mapped

    def sense_index(self) -> Ints:
        """:returns: ``(definition, term)`` index pairs, one row per sense, in no particular order."""
        rows = self.db.execute("SELECT definition, term FROM senses").fetchall()
        return np.array(rows, np.int64).reshape(-1, 2)

    def frequencies(self) -> npt.NDArray[np.float64]:
        """:returns: wordfreq frequency of each term, by term index."""
        return np.array([f for (f,) in self.db.execute("SELECT frequency FROM terms ORDER BY id")], np.float64)

    def find(self, text: str) -> int | None:
        """
        :param text: A term, or an inflected or variant spelling of one.
        :returns: Index of the matching term, preferring an exact-case match over a case-insensitive one and a
            term over a spelling; among several bases (e.g. "leaves"), the most frequent. ``None`` if unknown.
        """
        for query in _FIND:
            if row := self.db.execute(query, (text,)).fetchone():
                return int(row[0])
        return None

    def bases(self, form: str) -> list[str]:
        """
        :param form: An inflected or variant spelling, matched exactly, else ignoring (ASCII) case.
        :returns: The terms it is a spelling of, most frequent first; empty if none.
        """
        for collation in ("BINARY", "NOCASE"):
            rows = self.db.execute(
                "SELECT DISTINCT t.text, t.frequency FROM spellings s JOIN terms t ON t.id = s.term"
                f" WHERE s.form = ? COLLATE {collation} ORDER BY t.frequency DESC, t.text",
                (form,),
            ).fetchall()
            if rows:
                return [text for text, _ in rows]
        return []

    def entry(self, term: int) -> tuple[str, str | None, list[tuple[int, str, str, tuple[str, ...]]]]:
        """
        :param term: Term index.
        :returns: The term's text, pronunciation (or ``None``), and senses in dictionary order as
            ``(definition index, definition text, part of speech, tags)``.
        """
        text, ipa = self.db.execute("SELECT text, ipa FROM terms WHERE id = ?", (term,)).fetchone()
        senses = self.db.execute(
            "SELECT s.definition, d.text, s.pos, s.tags FROM senses s JOIN definitions d ON d.id = s.definition"
            " WHERE s.term = ? ORDER BY s.rowid",
            (term,),
        )
        return text, ipa, [(definition, gloss, pos, _split_tags(tags)) for definition, gloss, pos, tags in senses]

    def terms(self) -> Iterator[str]:
        """:returns: Every term's text, alphabetically (by code point), read lazily."""
        return (text for (text,) in self.db.execute("SELECT text FROM terms ORDER BY id"))

    def single_words(self) -> list[tuple[str, int, bool]]:
        """
        :returns: ``(spelling, term index, is the term itself)`` of every one-word term and inflected or variant
            spelling (whose term is its base).
        """
        rows = self.db.execute(
            "SELECT text, id, 1 FROM terms WHERE instr(text, ' ') = 0"
            " UNION ALL SELECT form, term, 0 FROM spellings WHERE instr(form, ' ') = 0"
        )
        return [(spelling, term, bool(own)) for spelling, term, own in rows]

    def describe(self, term: int, definition: int) -> tuple[str, str, str, tuple[str, ...]]:
        """
        :param term: Term index.
        :param definition: Index of a definition of that term.
        :returns: The sense's term text, definition text, part of speech and tags.
        """
        text, gloss, pos, tags = self.db.execute(
            "SELECT t.text, d.text, s.pos, s.tags FROM senses s"
            " JOIN terms t ON t.id = s.term JOIN definitions d ON d.id = s.definition"
            " WHERE s.term = ? AND s.definition = ? LIMIT 1",
            (term, definition),
        ).fetchone()
        return text, gloss, pos, _split_tags(tags)

    def senses_of(self, terms: Ints, definitions: Ints) -> dict[tuple[int, int], tuple[str, set[str]]]:
        """
        :param terms: Term indices.
        :param definitions: Definition indices.
        :returns: ``(term, definition)`` -> definition text and parts of speech, for every sense joining one of
            ``terms`` to one of ``definitions``.
        """
        wanted = (",".join(map(str, np.unique(ids).tolist())) for ids in (terms, definitions))
        senses: dict[tuple[int, int], tuple[str, set[str]]] = {}
        for term, definition, text, pos in self.db.execute(
            "SELECT s.term, s.definition, d.text, s.pos FROM senses s JOIN definitions d ON d.id = s.definition"
            " WHERE s.term IN ({}) AND s.definition IN ({})".format(*wanted)  # integers; too many for parameters
        ):
            senses.setdefault((term, definition), (text, set()))[1].add(pos)
        return senses

    def sample_definitions(self, size: int) -> list[str]:
        """:returns: About ``size`` definition texts (all, if fewer), evenly spaced, so always the same ones."""
        count = self.manifest.counts["definitions"]
        ids = range(0, count, max(count // size, 1))
        wanted = ",".join(map(str, ids))
        return [text for (text,) in self.db.execute(f"SELECT text FROM definitions WHERE id IN ({wanted})")]

    def verify(self) -> None:
        """:raises PackError: If any file's sha256 differs from the manifest's."""
        for name, expected in self.manifest.files.items():
            if _sha256(self.directory / name) != expected:
                raise PackError(f"{self.directory / name}: checksum mismatch")

    def close(self) -> None:
        """Close the database and drop the memory maps (freed once no array derived from them remains)."""
        self._close_db()  # idempotent: runs the close only once
        for mapped in ("vectors", "prefix"):
            self.__dict__.pop(mapped, None)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: type[BaseException] | BaseException | TracebackType | None) -> None:
        self.close()


_LEXICON, _VECTORS, _PREFIX = "lexicon.sqlite", "vectors.npy", "prefix.npy"

_SCHEMA = """
CREATE TABLE terms (id INTEGER PRIMARY KEY, text TEXT NOT NULL UNIQUE, frequency REAL NOT NULL, ipa TEXT);
CREATE TABLE definitions (id INTEGER PRIMARY KEY, text TEXT NOT NULL);
CREATE TABLE senses (term INTEGER NOT NULL, definition INTEGER NOT NULL, pos TEXT NOT NULL, tags TEXT NOT NULL);
CREATE TABLE spellings (form TEXT NOT NULL, term INTEGER NOT NULL);
CREATE INDEX senses_term ON senses (term);
CREATE INDEX senses_definition ON senses (definition);
CREATE INDEX spellings_form ON spellings (form);
CREATE INDEX terms_text_nocase ON terms (text COLLATE NOCASE);
CREATE INDEX spellings_form_nocase ON spellings (form COLLATE NOCASE);
"""
_FIND = (  # term lookup, most specific first: exact term, exact spelling, then the same ignoring (ASCII) case
    "SELECT id FROM terms WHERE text = ?",
    "SELECT t.id FROM spellings s JOIN terms t ON t.id = s.term WHERE s.form = ? ORDER BY t.frequency DESC",
    "SELECT id FROM terms WHERE text = ? COLLATE NOCASE ORDER BY frequency DESC",
    "SELECT t.id FROM spellings s JOIN terms t ON t.id = s.term WHERE s.form = ? COLLATE NOCASE"
    " ORDER BY t.frequency DESC",
)


def _read_only(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise PackError(f"missing {path}")
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def _split_tags(stored: str) -> tuple[str, ...]:
    return tuple(filter(None, stored.split(",")))  # stored comma-joined; "" means no tags


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
