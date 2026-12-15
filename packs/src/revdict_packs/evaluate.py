"""Reverse-lookup evaluation of candidate vector reductions on a language's evaluation set.

Hill et al. (2016) threat to validity: its "seen"/"unseen" descriptions are WordNet glosses, which may overlap
Wiktionary definitions and inflate scores. The 200 human-written descriptions ("human") are the trustworthy set.
"""

import json
import zipfile
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from revdict.embed import MODEL_DIMS
from revdict.pack import DIMS, Lexicon, quantize, truncate
from revdict.search import RARITY_SCALE, rareness
from revdict_packs import DOWNLOADS_DIR
from revdict_packs.files import fetch

HILL_URL = (
    "https://drive.usercontent.google.com/download?id=1ihfElRULa6bg_jpwzeHSJEC2KQc_w25p&export=download&confirm=t"
)
HILL_SHA256 = "f0f5a28e9d0b93c2392f5d5589b2fd8120324c9a1315ecd4cd6583c51b4f028b"  # MultiRD mirror of the data
PACK_VARIANT = f"truncate-{DIMS}-int8"  # the reduction packs ship; rarity is scored on it
RARITIES = (-1.0, -0.5, -0.25, -0.1, 0.25)  # Engine rarity settings to compare against 0 (off)
HILL_SETS = {"seen": "data_test_500_rand1_seen", "unseen": "data_test_500_rand1_unseen", "human": "data_desc_c"}

Floats = npt.NDArray[np.float32]
Reduce = Callable[[Floats], Floats]
Case = tuple[str, str]  # (description, target word)
Cases = dict[str, list[Case]]  # test set name -> cases
Results = dict[str, dict[str, dict[str, float]]]  # variant -> test set -> metric -> value


def hill2016() -> Cases:
    """
    Download (once) and load the Hill et al. (2016) English reverse-dictionary test sets.

    :returns: Cases of the ``seen``, ``unseen`` and ``human`` test sets.
    :raises ValueError: If the download's sha256 mismatches.
    """
    archive = DOWNLOADS_DIR / "hill2016-multird-data.zip"
    fetch(HILL_URL, archive, HILL_SHA256)
    with zipfile.ZipFile(archive) as data:
        return {
            name: [(case["definitions"], case["word"]) for case in json.loads(data.read(f"data/{file}.json"))]
            for name, file in HILL_SETS.items()
        }


EVAL_SETS: dict[str, Callable[[], Cases]] = {"hill2016": hill2016}  # name used in pack.toml -> loader


class TermRanker:
    """Ranks terms by their best-matching definition, as the library scores them (without its shortlist)."""

    BATCH = 32  # queries per matrix product: bounds memory to BATCH x senses scores

    def __init__(self, lexicon: Lexicon) -> None:
        """
        :param lexicon: Lexicon whose senses are grouped by term, in term order, with every term having one.
        :raises ValueError: If the senses are not grouped that way (the max-per-term reduction relies on it).
        """
        sense_term = np.array([s.term for s in lexicon.senses])
        self._sense_definition = np.array([s.definition for s in lexicon.senses])
        self._starts = np.flatnonzero(np.r_[True, sense_term[1:] != sense_term[:-1]])  # each term's first sense
        if not np.array_equal(sense_term[self._starts], np.arange(len(lexicon.terms))):
            raise ValueError("every term needs at least one sense, grouped in term order")
        self._index = {term.text: i for i, term in enumerate(lexicon.terms)}

    def ranks(
        self, queries: Floats, definitions: Floats, targets: list[str], bias: Floats | None = None
    ) -> npt.NDArray[np.float64]:
        """
        :param queries: Query vectors, row-aligned with ``targets``.
        :param definitions: Definition vectors in the same space as ``queries``.
        :param targets: Expected word per query.
        :param bias: Score added per term (e.g. the Engine's rarity term), if any.
        :returns: 1-based rank of each target among all terms (ties favour the target); ``inf`` when the
            target is not in the lexicon.
        """
        out = np.full(len(targets), np.inf)
        for start in range(0, len(targets), self.BATCH):
            sims = queries[start : start + self.BATCH] @ definitions.T
            scores = np.maximum.reduceat(sims[:, self._sense_definition], self._starts, axis=1)
            if bias is not None:
                scores += bias
            for row, target in enumerate(targets[start : start + self.BATCH]):
                if (term := self._index.get(target)) is not None:
                    out[start + row] = 1 + np.count_nonzero(scores[row] > scores[row, term])
        return out


def variants(definitions: Floats, seed: int = 0) -> dict[str, tuple[Reduce, Reduce]]:
    """
    :param definitions: Full-length definition vectors; a random subset of at most 50k rows fits the PCA basis.
    :param seed: Seed of that subset, so results are reproducible.
    :returns: Variant name -> (documents, queries) transforms of full-length vectors. ``int8`` variants
        quantise only the documents, as packs do; ``1bit`` variants binarise both sides, as a Hamming search would.
    """
    rng = np.random.default_rng(seed)
    fit = definitions[rng.choice(len(definitions), min(len(definitions), 50_000), replace=False)]
    mean = fit.mean(axis=0)
    basis = np.linalg.svd(fit - mean, full_matrices=False)[2]

    def pca(dims: int) -> Reduce:
        return lambda v: truncate((v - mean) @ basis.T, dims)

    def cut(dims: int) -> Reduce:
        return lambda v: truncate(v, dims)

    def int8(dims: int) -> Reduce:
        return lambda v: truncate(quantize(truncate(v, dims)).astype(np.float32), dims)

    def bits(dims: int) -> Reduce:
        return lambda v: truncate(np.sign(truncate(v, dims)), dims)  # cosine of sign vectors ~ Hamming

    out: dict[str, tuple[Reduce, Reduce]] = {}
    for dims in (64, 128, 256, 512, MODEL_DIMS):
        out[f"truncate-{dims}"] = (cut(dims), cut(dims))
        out[f"pca-{dims}"] = (pca(dims), pca(dims))
    for dims in (256, 512):
        out[f"truncate-{dims}-int8"] = (int8(dims), cut(dims))
    for dims in (512, MODEL_DIMS):
        out[f"truncate-{dims}-1bit"] = (bits(dims), bits(dims))
    return out


def evaluate(lexicon: Lexicon, definitions: Floats, queries: dict[str, Floats], cases: Cases) -> Results:
    """
    Rank every case's target word under each candidate reduction, and under each :data:`RARITIES` setting on the
    reduction packs ship (named ``<variant>-rarity<setting>``). Ranking is exhaustive: no shortlist stage.

    :param lexicon: Lexicon whose definitions are row-aligned with ``definitions``.
    :param definitions: Full-length unit vectors, one row per definition.
    :param queries: Test set name -> full-length query vectors, row-aligned with ``cases``.
    :param cases: Test set name -> (description, target word) pairs.
    :returns: Variant -> test set -> ``acc@1``, ``acc@10``, ``acc@100``, ``median_rank`` and ``coverage``
        (share of targets in the lexicon; targets outside it count as misses).
    """
    ranker = TermRanker(lexicon)
    rare = rareness([term.frequency for term in lexicon.terms])
    results = {}
    for name, (documents, query) in variants(definitions).items():
        reduced = documents(definitions)
        biases: dict[str, Floats | None] = {name: None}
        if name == PACK_VARIANT:
            biases |= {f"{name}-rarity{rarity:+.2f}": rarity * RARITY_SCALE * rare for rarity in RARITIES}
        for label, bias in biases.items():
            results[label] = {
                set_name: _metrics(
                    ranker.ranks(query(queries[set_name]), reduced, [word for _, word in set_cases], bias)
                )
                for set_name, set_cases in cases.items()
            }
    return results


def summary(results: Results) -> str:
    """
    :param results: Output of :func:`evaluate`.
    :returns: Fixed-width table of acc@1/@10/@100 per variant and test set, after a line of per-set coverage
        (which depends only on the lexicon, so it is the same for every variant).
    """
    sets = next(iter(results.values()), {})
    lines = [
        "coverage: " + " · ".join(f"{name} {metrics['coverage']:.3f}" for name, metrics in sets.items()),
        f"{'variant':30}" + "".join(f"{name + ' @1/@10/@100':>20}" for name in sets),
    ]
    for variant, by_set in results.items():
        cells = (f"{m['acc@1']:8.2f}{m['acc@10']:6.2f}{m['acc@100']:6.2f}" for m in by_set.values())
        lines.append(f"{variant:30}" + "".join(cells))
    return "\n".join(lines)


def _metrics(ranks: npt.NDArray[np.float64]) -> dict[str, float]:
    return {
        "acc@1": float(np.mean(ranks <= 1)),
        "acc@10": float(np.mean(ranks <= 10)),
        "acc@100": float(np.mean(ranks <= 100)),
        "median_rank": float(np.median(ranks)),
        "coverage": float(np.mean(np.isfinite(ranks))),
    }
