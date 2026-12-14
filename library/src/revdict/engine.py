"""The public entry point: :class:`Engine`."""

from functools import lru_cache
from pathlib import Path
from types import TracebackType
from typing import Self

from revdict import storage
from revdict.embed import MODEL_ID, Embedder, Floats
from revdict.errors import NotInstalledError, PackError
from revdict.pack import Manifest, Pack
from revdict.results import Match, Result, Sense
from revdict.search import Index

ALLOWED_DIMS = (32, 64, 128, 256, 512)  # vector lengths the embedding model was trained to support
DEFAULT_RARITY = -0.25  # mild common-word preference: Hill human acc@10 .45 -> .48, gloss sets .41 -> .39 (CLAUDE.md)
QUERY_CACHE = 256  # embedded queries kept, so re-asking at other settings needs no model call
OPERATORS = ("${", "-{", "&{")  # query syntax (design §8), not supported yet


class Engine:
    """
    Reverse dictionary: describe a concept, get the words for it.

    Language packs and the embedding model load on first use and stay loaded while the engine is in use::

        import revdict

        rd = revdict.Engine("en")
        for match in rd.reverse("a vast body of salt water").matches:
            print(match.term, round(match.score, 3), match.sense.definition)

    They are released when the engine is discarded. To free their memory sooner, call :meth:`close` or use the
    engine as a context manager (``with revdict.Engine("en") as rd: ...``).

    Settings given here are defaults; each call can override them. Not thread-safe.
    """

    def __init__(
        self,
        input_lang: str = "en",
        output_lang: str | None = None,
        *,
        dims: int = 512,
        rarity: float = DEFAULT_RARITY,
        min_score: float | None = None,
        limit: int = 20,
        data_dir: Path | str | None = None,
    ) -> None:
        """
        :param input_lang: Language of the text you pass in.
        :param output_lang: Language of the words returned; ``None`` means ``input_lang``.
        :param dims: Vector length to compare at, one of ``32, 64, 128, 256, 512``. Shorter is faster and coarser.
        :param rarity: Word-frequency preference, from ``-1`` (favour common words) through ``0`` (off) to ``1``
            (favour rare words).
        :param min_score: Drop matches scoring below this; ``None`` keeps all.
        :param limit: Maximum number of matches per call.
        :param data_dir: Folder holding the model and packs; ``None`` means ``$REVDICT_HOME``, else the per-user
            data folder (e.g. ``~/Library/Application Support/revdict`` on macOS).
        :raises ValueError: If a setting is out of range.
        """
        _check(dims, rarity, limit)
        self.input_lang = input_lang
        self.output_lang = output_lang or input_lang
        self.dims = dims
        self.rarity = rarity
        self.min_score = min_score
        self.limit = limit
        self.data_dir = storage.root(data_dir)
        self._packs: dict[str, tuple[Pack, Index]] = {}
        self._embedder: Embedder | None = None
        self._embed_query = lru_cache(maxsize=QUERY_CACHE)(self._embed_uncached)

    def reverse(
        self,
        query: str,
        *,
        output_lang: str | None = None,
        dims: int | None = None,
        rarity: float | None = None,
        min_score: float | None = None,
        limit: int | None = None,
    ) -> Result:
        """
        Find the words that best match a description.

        Each word is scored by its closest definition, so a word with many meanings matches through whichever
        one fits. Arguments left as ``None`` take the engine's setting.

        :param query: Description of the concept, in any language the model reads.
        :param output_lang: Language of the words returned.
        :param dims: Vector length to compare at, one of ``32, 64, 128, 256, 512``.
        :param rarity: Word-frequency preference, ``-1`` (common) … ``0`` (off) … ``1`` (rare).
        :param min_score: Drop matches scoring below this.
        :param limit: Maximum number of matches.
        :returns: Matches by descending score.
        :raises ValueError: If ``query`` is blank or a setting is out of range.
        :raises NotImplementedError: If ``query`` uses query syntax (``${…}``, ``-{…}``, ``&{…}``), not
            supported yet.
        :raises NotInstalledError: If the language pack or the embedding model is not installed.
        :raises PackError: If the pack is corrupt or was built for a different model.
        """
        dims = self.dims if dims is None else dims
        rarity = self.rarity if rarity is None else rarity
        limit = self.limit if limit is None else limit
        _check(dims, rarity, limit)
        text = " ".join(query.split())
        if not text:
            raise ValueError("query is blank")
        if any(operator in text for operator in OPERATORS):
            raise NotImplementedError("query syntax (${…}, -{…}, &{…}) is not supported yet")

        pack, index = self._pack(output_lang or self.output_lang)
        hits = index.search(
            self._embed_query(text),
            dims=dims,
            rarity=rarity,
            limit=limit,
            min_score=self.min_score if min_score is None else min_score,
        )
        matches = []
        for hit in hits:  # only the few returned hits touch the database
            term, definition, pos, tags = pack.describe(hit.term, hit.definition)
            matches.append(Match(term, hit.score, Sense(definition, pos, tags)))
        return Result(tuple(matches))

    def close(self) -> None:
        """Release loaded packs and the model. The engine reloads them if used again."""
        for pack, _ in self._packs.values():
            pack.close()
        self._packs.clear()
        self._embedder = None
        self._embed_query.cache_clear()

    def __enter__(self) -> Self:
        """:returns: This engine."""
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        """Close the engine (see :meth:`close`)."""
        self.close()

    def _pack(self, lang: str) -> tuple[Pack, Index]:
        if lang not in self._packs:
            directory = storage.pack_dir(self.data_dir, lang)
            manifest_path = directory / "manifest.json"
            if not manifest_path.is_file():
                raise NotInstalledError(lang, directory)
            manifest = Manifest.load(manifest_path)  # checked before opening anything else
            if (manifest.lang, manifest.model) != (lang, MODEL_ID):
                raise PackError(
                    f"{directory}: pack is for {manifest.lang!r} with model {manifest.model!r}; "
                    f"expected {lang!r} with {MODEL_ID!r}"
                )
            pack = Pack(directory)
            self._packs[lang] = (pack, Index(pack))
        return self._packs[lang]

    def _embed_uncached(self, text: str) -> Floats:
        if self._embedder is None:
            self._embedder = Embedder(storage.model_dir(self.data_dir))
        return self._embedder.query(text)


def _check(dims: int, rarity: float, limit: int) -> None:
    if dims not in ALLOWED_DIMS:
        raise ValueError(f"dims must be one of {ALLOWED_DIMS}, got {dims!r}")
    if not -1 <= rarity <= 1:
        raise ValueError(f"rarity must be between -1 and 1, got {rarity!r}")
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit!r}")
