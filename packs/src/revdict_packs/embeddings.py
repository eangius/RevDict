"""
ABOUT: Embed every definition once into the immutable full-length float16 intermediate.
"""

import hashlib
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from revdict_packs import log
from revdict_packs.files import atomic

Embed = Callable[[Sequence[str]], npt.NDArray[np.float32]]


def embed_all(texts: Sequence[str], embed: Embed, cache: Path, chunk: int = 1024) -> npt.NDArray[np.float16]:
    """
    Embed ``texts`` in order, caching each fixed-size chunk on disk by the hash of its texts.

    An interrupted run resumes at the first uncached chunk, and a re-run recomputes only chunks
    whose texts changed. Inserting or removing a text shifts every later chunk boundary, so all
    chunks after it are recomputed. Progress is logged.

    :param texts: Texts to embed, e.g. a lexicon's deduplicated definitions.
    :param embed: Embeds a chunk of texts into one row each, e.g. :meth:`Embedder.documents`.
    :param cache: Directory for chunk files; use one per model, since cached vectors are only
        valid for the model that produced them.
    :param chunk: Texts per chunk: the unit of caching and of resuming.
    :returns: Array of shape ``(len(texts), model dims)``, row-aligned with ``texts``;
        shape ``(0, 0)`` if ``texts`` is empty.
    """
    cache.mkdir(parents=True, exist_ok=True)
    parts: list[npt.NDArray[np.float16]] = []
    started, done = time.monotonic(), 0
    for start in range(0, len(texts), chunk):
        batch = texts[start : start + chunk]
        key = hashlib.sha256("\n".join(batch).encode()).hexdigest()  # content, not position, so edits invalidate
        path = cache / f"{key}.npy"
        if not path.exists():
            with atomic(path) as partial:
                np.save(partial, embed(batch).astype(np.float16))
            done += len(batch)
            rate = done / (time.monotonic() - started)
            minutes_left = (len(texts) - start - len(batch)) / rate / 60
            log.info(
                "embedded %s/%s · %.0f/s · ~%.0f min left",
                f"{start + len(batch):,}",
                f"{len(texts):,}",
                rate,
                minutes_left,
            )
        parts.append(np.load(path))
    return np.concatenate(parts) if parts else np.empty((0, 0), np.float16)
