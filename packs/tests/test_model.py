"""
Model reproducibility: the pinned model, run by this platform's onnxruntime, gives vectors close enough to those packs
were built with that lookups are unaffected. Exact equality is not expected: the int8 model quantises activations on
the fly, so each CPU and onnxruntime version rounds differently (measured, 2026-12-15, 1,200 Hill et al. 2016 queries
vs the build machine, Apple silicon onnxruntime 1.32: x86 or onnxruntime 1.20-1.23 give cosine median 0.94, min 0.865,
with English acc@10 unchanged within noise). Real breakage scores far lower: no query instruction, no end-of-text
token or truncation to 4 tokens give minimum cosines of 0.31-0.52.

``reference_vectors.npz`` records the vectors on the machine that builds packs. To re-record it after a model change,
delete it and run this file there; the test writes it and skips. CI never records it.
"""

import os
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from revdict.embed import Embedder
from revdict_packs.model import model_folder

REFERENCE = Path(__file__).with_name("reference_vectors.npz")
MIN_COSINE = 0.85  # below harmless platform drift (0.865), above real breakage (0.52)
TEXTS = [  # definitions and queries alike: several languages, lengths, punctuation and non-ASCII
    "a vast body of salt water",
    "the day after today",
    "persona que ama los libros",
    "lieu où l'on conserve des livres",
    "dog",
    "A collection of books, periodicals, or other material, kept for reading or reference (e.g. a public library).",
    "(transitive) To pull apart with a snapping sound; to pop loose.",
    "ein großes Gewässer — Ozean!",
]


@pytest.fixture(scope="module")
def vectors() -> dict[str, dict[str, npt.NDArray[np.float32]]]:
    """Document and query vectors of :data:`TEXTS` by memory setting; the pack builder uses ``low_memory=False``."""
    embedders = {"fast": Embedder(model_folder(), low_memory=False), "lean": Embedder(model_folder(), low_memory=True)}
    return {
        setting: {"documents": embedder.documents(TEXTS), "queries": np.stack([embedder.query(t) for t in TEXTS])}
        for setting, embedder in embedders.items()
    }


# The model gives vectors close to those packs were built with, on this platform and onnxruntime version.
@pytest.mark.slow
def test__model_reproduces_the_build_vectors(vectors: dict[str, dict[str, npt.NDArray[np.float32]]]) -> None:
    built = vectors["fast"]
    if not REFERENCE.exists():
        assert not os.environ.get("CI"), f"{REFERENCE.name} is missing; record it on the pack build machine"
        np.savez(REFERENCE, texts=np.array(TEXTS), **built)
        pytest.skip(f"recorded {REFERENCE.name}; commit it")
    reference = np.load(REFERENCE)
    assert reference["texts"].tolist() == TEXTS, f"TEXTS changed: delete {REFERENCE.name} and re-record it"
    for kind, actual in built.items():
        cosines = _cosines(actual, reference[kind])
        print(f"{kind}: bit-identical {np.array_equal(actual, reference[kind])}, min cosine {cosines.min():.6f}")
        assert cosines.min() >= MIN_COSINE, f"{kind}: min cosine {cosines.min():.4f} vs the build machine"


# The low-memory model setting changes speed and memory only, never the vectors.
@pytest.mark.slow
def test__low_memory_setting_keeps_vectors_identical(vectors: dict[str, dict[str, npt.NDArray[np.float32]]]) -> None:
    for kind in ("documents", "queries"):
        assert np.array_equal(vectors["lean"][kind], vectors["fast"][kind])


def _cosines(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Row-wise cosine similarity."""
    return np.asarray((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), np.float32)
