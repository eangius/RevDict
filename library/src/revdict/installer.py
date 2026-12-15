"""
ABOUT: Puts the data revdict needs into its data folder: language packs from the release registry and the pinned
embedding model from Hugging Face. Every download is checked against a pinned sha256 before use, and each pack or
model folder is staged then swapped in whole, so an interrupted or failed download never leaves a partial install.
"""

import hashlib
import http.client
import json
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import IO

from revdict import registry, storage
from revdict.embed import INSTALLED_FILES, MODEL_FILES, MODEL_ID, MODEL_TOKENIZER, MODEL_URL, externalize
from revdict.errors import DownloadError, NotInstalledError, PackError
from revdict.pack import FORMAT_VERSION, MANIFEST, Pack

RELEASE_FILE = "release.json"  # release of an installed pack, written beside its files
UPSTREAM_GRAPH = "onnx/model_int8.onnx"  # the MODEL_FILES entry holding the graph with its weights inline
CHUNK_BYTES = 1 << 20
TIMEOUT_SECONDS = 60  # per socket operation, so a stalled server fails instead of hanging
MEMBER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # pack archives are flat: plain file names only


def download(lang: str, *, data_dir: Path | str | None = None) -> None:
    """
    Install the embedding model if missing, and install or update the ``lang`` pack to its newest release
    compatible with this version of revdict. Needs network access; what is already current is not re-downloaded.

    :param lang: Language code, e.g. ``"en"``.
    :param data_dir: Data folder, as for :class:`revdict.Engine`.
    :raises DownloadError: If no compatible pack is released, the network fails, or a download is corrupt.
    """
    root = storage.root(data_dir)
    install_pack(root, lang)  # first: fails fast, before the large model download, if no pack is released
    install_model(root)


def installed(*, data_dir: Path | str | None = None) -> list[str]:
    """
    :param data_dir: Data folder, as for :class:`revdict.Engine`.
    :returns: Codes of the installed language packs, sorted.
    """
    return sorted(manifest.parent.name for manifest in storage.packs_dir(storage.root(data_dir)).glob(f"*/{MANIFEST}"))


def remove(lang: str, *, data_dir: Path | str | None = None) -> None:
    """
    Delete an installed language pack. The embedding model, shared by all languages, is kept.

    :param lang: Language code.
    :param data_dir: Data folder, as for :class:`revdict.Engine`.
    :raises NotInstalledError: If the pack is not installed.
    """
    directory = storage.pack_dir(storage.root(data_dir), lang)
    if not (directory / MANIFEST).is_file():
        raise NotInstalledError(lang, directory)
    shutil.rmtree(directory)


def install_pack(root: Path, lang: str) -> None:
    """Install or update the ``lang`` pack under ``root`` to the newest compatible release (see :func:`download`)."""
    entry = _newest(published_index(), lang)
    target = storage.pack_dir(root, lang)
    if _installed_entry(target) == entry:
        return
    with staging(target) as staged:
        archive = staged.with_suffix(".tar.xz")
        _fetch(entry.url, archive, entry.sha256, f"{lang} pack v{entry.version}")
        _unpack(archive, staged)
        with Pack(staged, lang=lang, model=MODEL_ID) as pack:
            pack.verify()
        (staged / RELEASE_FILE).write_text(json.dumps(asdict(entry), indent=2, sort_keys=True) + "\n")


def install_model(root: Path) -> None:
    """Install the pinned embedding model under ``root`` unless already there: download its upstream files, then
    convert them to the installed layout (:func:`revdict.embed.externalize`)."""
    target = storage.model_dir(root)
    if all((target / name).is_file() for name in INSTALLED_FILES):
        return
    with staging(target) as staged:
        downloads = staged.with_name(f"{staged.name}-upstream")
        for file, sha256 in MODEL_FILES.items():
            _fetch(MODEL_URL.format(file=file), downloads / Path(file).name, sha256, f"embedding model {file}")
        staged.mkdir()
        externalize(downloads / Path(UPSTREAM_GRAPH).name, staged)
        shutil.move(downloads / MODEL_TOKENIZER, staged / MODEL_TOKENIZER)


def published_index() -> registry.Index:
    """
    :returns: The published pack registry; empty if nothing is published yet (HTTP 404).
    :raises DownloadError: If the registry cannot be read.
    """
    with _network("the pack registry"):
        try:
            with urllib.request.urlopen(registry.INDEX_URL, timeout=TIMEOUT_SECONDS) as response:
                return registry.Index.loads(response.read().decode())
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
    return registry.Index()


@contextmanager
def staging(target: Path) -> Iterator[Path]:
    """
    Build a replacement for the folder ``target`` that is swapped in whole, so readers never see a partial one.

    :param target: Folder to create or replace.
    :returns: Context yielding a not-yet-existing path to build the replacement at; it replaces ``target`` only
        if the block completes, and is discarded otherwise.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=f".{target.name}-") as work:
        staged = Path(work) / "new"
        yield staged
        if target.exists() or target.is_symlink():
            target.rename(Path(work) / "old")  # deleted with the work folder
        staged.rename(target)


def _newest(index: registry.Index, lang: str) -> registry.Release:
    releases = [entry for entry in index.entries if entry.lang == lang]
    compatible = [entry for entry in releases if (entry.format_version, entry.model) == (FORMAT_VERSION, MODEL_ID)]
    if not compatible:
        hint = "; a newer version of revdict may support it" if releases else ""
        raise DownloadError(f"no {lang!r} language pack is released for this version of revdict{hint}")
    return max(compatible, key=lambda entry: entry.version)


def _installed_entry(directory: Path) -> registry.Release | None:
    path = directory / RELEASE_FILE
    return registry.Release(**json.loads(path.read_text())) if path.is_file() else None


@contextmanager
def _network(what: str) -> Iterator[None]:
    try:
        yield
    except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as error:
        raise DownloadError(f"could not download {what}: {error}") from error


def _fetch(url: str, dest: Path, sha256: str, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _network(label), urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response, dest.open("wb") as out:
        digest = _copy(response, out, int(response.headers.get("Content-Length") or 0), label)
    if digest != sha256:
        raise DownloadError(f"{url}: sha256 {digest}, expected {sha256}")


def _copy(source: IO[bytes], out: IO[bytes], total: int, label: str) -> str:
    """Copy while hashing and reporting progress on stderr (a line per 10%, or in place on a terminal)."""
    stream = sys.stderr
    live = stream is not None and stream.isatty()
    step = 1 if live else 10
    digest, done, shown = hashlib.sha256(), 0, -step
    while chunk := source.read(CHUNK_BYTES):
        out.write(chunk)
        digest.update(chunk)
        done += len(chunk)
        percent = done * 100 // total if total else 0
        if stream is not None and total and percent >= shown + step:
            shown = percent - percent % step
            end = "" if live and shown < 100 else "\n"
            line = f"\rrevdict: downloading {label}: {shown}% of {total / 1e6:,.0f} MB"
            print(line, end=end, file=stream, flush=True)
    return digest.hexdigest()


def _unpack(archive: Path, directory: Path) -> None:
    """Extract a pack archive, accepting only plain files with plain names (no paths, links or devices)."""
    directory.mkdir()
    with tarfile.open(archive) as tar:
        for member in tar:
            source = tar.extractfile(member) if member.isfile() else None
            if source is None or not MEMBER_NAME.fullmatch(member.name):
                raise PackError(f"{archive}: unexpected archive member {member.name!r}")
            with source, (directory / member.name).open("wb") as out:
                shutil.copyfileobj(source, out, CHUNK_BYTES)
    archive.unlink()
