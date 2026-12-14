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
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np
import numpy.typing as npt

from revdict.errors import PackError

FORMAT_VERSION = 1
DIMS = 512  # truncate + int8; chosen on the full English eval (CLAUDE.md, Pending decisions)
PREFIX_DIMS = 64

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
    manifest.save(directory / _MANIFEST)
    return manifest


class Pack:
    """Read-only view of a pack on disk; vectors are memory-mapped, not loaded."""

    def __init__(self, directory: Path) -> None:
        if not (directory / _MANIFEST).is_file():
            raise PackError(f"no pack at {directory}")
        self.directory = directory
        self.manifest = Manifest.load(directory / _MANIFEST)
        self.vectors: npt.NDArray[np.int8] = np.load(directory / _VECTORS, mmap_mode="r")
        self.prefix: npt.NDArray[np.float16] = np.load(directory / _PREFIX, mmap_mode="r")
        self.db = _read_only(directory / _LEXICON)
        self._close_db = weakref.finalize(self, self.db.close)  # on garbage collection or exit, if not closed first

    def lexicon(self) -> Lexicon:
        """:returns: The whole text side, loaded into memory (for building and evaluation, not search)."""
        return Lexicon.load(self.directory / _LEXICON)

    def sense_index(self) -> Ints:
        """:returns: ``(definition, term)`` index pairs, one row per sense, in no particular order."""
        rows = self.db.execute("SELECT definition, term FROM senses").fetchall()
        return np.array(rows, np.int64).reshape(-1, 2)

    def frequencies(self) -> npt.NDArray[np.float64]:
        """:returns: wordfreq frequency of each term, by term index."""
        return np.array([f for (f,) in self.db.execute("SELECT frequency FROM terms ORDER BY id")], np.float64)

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

    def verify(self) -> None:
        """:raises PackError: If any file's sha256 differs from the manifest's."""
        for name, expected in self.manifest.files.items():
            if _sha256(self.directory / name) != expected:
                raise PackError(f"{self.directory / name}: checksum mismatch")

    def close(self) -> None:
        """Close the database; memory maps are released with the object."""
        self._close_db()  # idempotent: runs the close only once

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: type[BaseException] | BaseException | TracebackType | None) -> None:
        self.close()


_MANIFEST, _LEXICON, _VECTORS, _PREFIX = "manifest.json", "lexicon.sqlite", "vectors.npy", "prefix.npy"

_SCHEMA = """
CREATE TABLE terms (id INTEGER PRIMARY KEY, text TEXT NOT NULL UNIQUE, frequency REAL NOT NULL, ipa TEXT);
CREATE TABLE definitions (id INTEGER PRIMARY KEY, text TEXT NOT NULL);
CREATE TABLE senses (term INTEGER NOT NULL, definition INTEGER NOT NULL, pos TEXT NOT NULL, tags TEXT NOT NULL);
CREATE TABLE spellings (form TEXT NOT NULL, term INTEGER NOT NULL);
CREATE INDEX senses_term ON senses (term);
CREATE INDEX senses_definition ON senses (definition);
CREATE INDEX spellings_form ON spellings (form);
"""


def _read_only(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise PackError(f"missing {path}")
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def _split_tags(stored: str) -> tuple[str, ...]:
    return tuple(filter(None, stored.split(",")))  # stored comma-joined; "" means no tags


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
