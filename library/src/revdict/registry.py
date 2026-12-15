"""
ABOUT: How language packs are distributed: one immutable ``.tar.xz`` GitHub Release asset per pack version,
listed in a registry ``index.json`` held by one fixed release. The pack builder writes both; the library reads them.
"""

import hashlib
import io
import json
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

from revdict.pack import MANIFEST, Manifest

REPOSITORY = "eangius/RevDict"
INDEX_TAG = "packs-index"  # fixed release whose index.json asset is replaced on every pack release
INDEX_URL = f"https://github.com/{REPOSITORY}/releases/download/{INDEX_TAG}/index.json"  # read by revdict.installer
INDEX_VERSION = 1
LICENSES = {  # pack licence id -> name and URI
    "CC-BY-SA-4.0": "Creative Commons Attribution-ShareAlike 4.0 International licence "
    "(https://creativecommons.org/licenses/by-sa/4.0/)"
}


@dataclass(frozen=True)
class Release:
    """One released pack version, as listed in the registry.

    :param lang: Language code.
    :param version: The language's pack version: one counter, bumped for any change of data or format.
    :param format_version: Pack format version (:data:`revdict.pack.FORMAT_VERSION`) the archive holds.
    :param model: Embedding model id the vectors were built with.
    :param url: Download URL of the archive.
    :param sha256: Digest of the archive.
    :param size: Archive size in bytes.
    """

    lang: str
    version: int
    format_version: int
    model: str
    url: str
    sha256: str
    size: int

    @staticmethod
    def tag(lang: str, version: int) -> str:
        """:returns: Release tag of a pack version, e.g. ``pack-en-v1``."""
        return f"pack-{lang}-v{version}"

    @staticmethod
    def archive_name(lang: str, version: int) -> str:
        """:returns: File name of a pack version's archive, e.g. ``revdict-pack-en-v1.tar.xz``."""
        return f"revdict-{Release.tag(lang, version)}.tar.xz"


@dataclass(frozen=True)
class Index:
    """The registry: every released pack version, sorted by language then version."""

    entries: tuple[Release, ...] = ()

    @classmethod
    def loads(cls, text: str) -> Self:
        """
        :param text: Contents of ``index.json``.
        :returns: The registry.
        :raises ValueError: If the index version is not :data:`INDEX_VERSION`.
        """
        data = json.loads(text)
        if data.get("index_version") != INDEX_VERSION:
            raise ValueError(f"index version {data.get('index_version')}, expected {INDEX_VERSION}")
        return cls(tuple(Release(**entry) for entry in data["packs"]))

    def dumps(self) -> str:
        """:returns: Contents of ``index.json``."""
        packs = [asdict(entry) for entry in self.entries]
        return json.dumps({"index_version": INDEX_VERSION, "packs": packs}, indent=2, sort_keys=True) + "\n"

    def add(self, entry: Release) -> Self:
        """
        :param entry: A pack version to list; re-adding an identical entry is a no-op.
        :returns: A registry with the entry, sorted.
        :raises ValueError: If that version is already listed with other content (released assets are immutable),
            or is not newer than the language's latest version.
        """
        if entry in self.entries:
            return self
        listed = [e.version for e in self.entries if e.lang == entry.lang]
        if entry.version in listed:
            raise ValueError(f"{Release.tag(entry.lang, entry.version)} is already released with other content")
        if listed and entry.version < max(listed):
            raise ValueError(
                f"{Release.tag(entry.lang, entry.version)} is older than v{max(listed)}; versions only grow"
            )
        return type(self)(tuple(sorted((*self.entries, entry), key=lambda e: (e.lang, e.version))))


def write_archive(pack: Path, directory: Path, version: int) -> Release:
    """Package a pack as its release archive, with its licence and attribution inside, plus a ``.sha256`` file.

    The archive is reproducible: members are sorted and carry no timestamps or owners, so the same pack
    files give the same archive bytes.

    :param pack: Assembled pack folder (see :mod:`revdict.pack`).
    :param directory: Output folder; created if missing.
    :param version: The language's pack version.
    :returns: The registry entry of the archive.
    :raises ValueError: If the pack's licence is unknown.
    """
    manifest = Manifest.load(pack / MANIFEST)
    if manifest.license not in LICENSES:
        raise ValueError(f"{pack}: unknown licence {manifest.license!r}")
    members = {name: (pack / name).read_bytes() for name in (MANIFEST, *manifest.files)}
    members |= {"LICENSE": _license(manifest).encode(), "ATTRIBUTION": _attribution(manifest, version).encode()}

    name = Release.archive_name(manifest.lang, version)
    archive = directory / name
    partial = directory / f"{name}.partial"
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(partial, "w:xz", format=tarfile.USTAR_FORMAT) as tar:
        for member in sorted(members):
            data = members[member]
            info = tarfile.TarInfo(member)
            info.size, info.mode, info.mtime = len(data), 0o644, 0  # uid, gid, owner names default to 0 / ""
            tar.addfile(info, io.BytesIO(data))
    partial.replace(archive)

    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    (directory / f"{name}.sha256").write_text(f"{digest}  {name}\n")  # `shasum -c` format
    return Release(
        lang=manifest.lang,
        version=version,
        format_version=manifest.format_version,
        model=manifest.model,
        url=f"https://github.com/{REPOSITORY}/releases/download/{Release.tag(manifest.lang, version)}/{name}",
        sha256=digest,
        size=archive.stat().st_size,
    )


def _license(manifest: Manifest) -> str:
    return f"The data in this language pack is licensed under the {LICENSES[manifest.license]}.\n"


def _attribution(manifest: Manifest, version: int) -> str:
    sources = "".join(f"  {name}: {source}\n" for name, source in sorted(manifest.sources.items()))
    return (
        f"revdict language pack '{manifest.lang}', version {version}.\n\n"
        f"{manifest.attribution}\n"
        f"Wiktionary definitions are by Wiktionary contributors.\n"
        f"Changes: entries were filtered and deduplicated, and each definition was embedded as a vector with "
        f"{manifest.model}.\n\n"
        f"Sources:\n{sources}\n"
        f"Licence: see LICENSE.\n"
    )
