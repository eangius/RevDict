"""File helpers that keep the build cache trustworthy: a file only appears under its final name once it is complete
and, when pinned, verified. An interrupted or corrupt step therefore never looks cached on the next run."""

import hashlib
import shutil
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

TIMEOUT_SECONDS = 60  # per socket operation, so a stalled server fails a CI job instead of hanging it


@contextmanager
def atomic(path: Path) -> Iterator[Path]:
    """
    Write to a temporary sibling that replaces ``path`` only if the block completes.

    :param path: Final destination; its parent is created if missing.
    :returns: Context yielding the temporary path to write (same suffix, so ``np.save`` keeps it).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.partial{path.suffix}")
    yield partial
    partial.replace(path)


def fetch(url: str, dest: Path, sha256: str | None = None) -> str:
    """
    Download ``url`` to ``dest`` unless already present, verifying it before it is kept.

    :param url: Source URL.
    :param dest: Local destination; an existing file is reused, not re-downloaded.
    :param sha256: Expected digest, or ``None`` to accept any content (the digest is still returned).
    :returns: The file's sha256.
    :raises ValueError: If ``sha256`` is given and does not match; a fresh download is then discarded.
    """
    if dest.exists():
        return _verified(dest, sha256)
    with atomic(dest) as partial:
        with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        try:
            digest = _verified(partial, sha256)
        except ValueError:
            partial.unlink()
            raise
    return digest


def _verified(path: Path, sha256: str | None) -> str:
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if sha256 and digest != sha256:
        raise ValueError(f"{path}: sha256 {digest}, expected {sha256}")
    return digest
