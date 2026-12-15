"""The public entry point: :class:`Engine`."""

from collections.abc import Iterator
from functools import cached_property, lru_cache
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np

from revdict import installer, storage
from revdict.embed import MODEL_ID, Embedder
from revdict.errors import NotInstalledError, TermNotFoundError
from revdict.pack import MANIFEST, Floats, Pack, truncate
from revdict.results import Entry, Match, Result, Sense, SimilarGroup, Suggestion
from revdict.search import Hit, Index
from revdict.spell import Speller
from revdict.wording import Wording

ALLOWED_DIMS = (32, 64, 128, 256, 512)  # vector lengths the embedding model was trained to support
DEFAULT_LANG = "en"  # the first language with a pack
DEFAULT_RARITY = -0.25  # mild common-word preference; English acc@10: human descriptions .45 -> .48, glosses .41 -> .39
QUERY_CACHE = 256  # embedded queries kept (~1 MB), so re-asking at other settings needs no model call
OPERATORS = ("${", "-{", "&{")  # planned query syntax: sub-query, exclusion, spelling pattern
SPELL_LIMIT = 10  # suggestions per spelling check, unless a limit is given
SPELL_HINTS = 5  # suggestions carried by TermNotFoundError


class Engine:
    """
    Dictionary engine for one language: reverse lookup (describe a concept, get the word), definitions, similar
    words or translations, and spelling suggestions. Calling the engine picks the right one for the text::

        import revdict

        with revdict.Engine("en") as rd:
            print(rd("a vast body of salt water").matches[0].term)  # reverse lookup
            print(rd("ocean").entry.senses[0].definition)  # definition
            print(rd("tommorow").suggestions[0].term)  # spelling

    The engine also works as a read-only mapping of its language's terms: ``"ocean" in rd``, ``rd["ocean"]``
    (an :class:`Entry`), ``len(rd)`` and ``for term in rd``.

    A language's pack loads on its first lookup, and the embedding model on the first reverse lookup, the only kind
    that needs it. Missing data downloads unless ``offline`` (see :doc:`installation`); it stays loaded until
    :meth:`close`. Settings given here are defaults that each call can override. Not thread-safe.

    Any lookup may also raise :class:`DownloadError` (missing data could not be downloaded),
    :class:`NotInstalledError` (missing data while ``offline``) or :class:`PackError` (corrupt pack).
    """

    def __init__(
        self,
        input_lang: str = DEFAULT_LANG,
        output_lang: str | None = None,
        *,
        dims: int = 512,
        rarity: float = DEFAULT_RARITY,
        min_score: float | None = None,
        limit: int = 20,
        data_dir: Path | str | None = None,
        offline: bool = False,
        low_memory: bool = True,
    ) -> None:
        """
        :param input_lang: Language of the words you pass in.
        :param output_lang: Language of the words returned; ``None`` means the input language of each call. A
            different language turns similar words into translations.
        :param dims: Vector length to compare at, one of ``32, 64, 128, 256, 512``. Shorter is faster and coarser.
        :param rarity: Word-frequency preference, from ``-1`` (favour common words) through ``0`` (off) to ``1``
            (favour rare words).
        :param min_score: Drop matches scoring below this; ``None`` keeps all.
        :param limit: Maximum number of matches per call (per sense, for similar words).
        :param data_dir: Folder holding the model and packs; ``None`` means ``$REVDICT_HOME``, else the per-user
            data folder (e.g. ``~/Library/Application Support/revdict`` on macOS).
        :param offline: Never download: missing data raises :class:`NotInstalledError` instead.
        :param low_memory: Trade speed for memory in the embedding model. Measured on English (Apple M3 Pro):
            ``True`` ~180 MB of private memory and ~62 ms per reverse lookup; ``False`` ~600 MB and ~50 ms.
            Results are identical either way.
        :raises ValueError: If a setting is out of range.
        """
        _check(dims, rarity, limit)
        self.input_lang = input_lang
        self.output_lang = output_lang
        self.dims = dims
        self.rarity = rarity
        self.min_score = min_score
        self.limit = limit
        self.data_dir = storage.root(data_dir)
        self.offline = offline
        self.low_memory = low_memory
        self._languages: dict[str, _Language] = {}
        self._embedder: Embedder | None = None
        self._embed_query = lru_cache(maxsize=QUERY_CACHE)(self._embed_uncached)

    def __call__(
        self,
        text: str,
        *,
        input_lang: str | None = None,
        output_lang: str | None = None,
        dims: int | None = None,
        rarity: float | None = None,
        min_score: float | None = None,
        limit: int | None = None,
    ) -> Result:
        """
        Look ``text`` up the way it reads:

        1. a known term, or an inflected or variant spelling of one: its entry and similar words (``"define"``);
        2. a single unknown word: spelling suggestions (``"spell"``);
        3. anything else: a reverse lookup (``"reverse"``).

        Call :meth:`reverse`, :meth:`define`, :meth:`similar` or :meth:`spell` to force a mode, e.g.
        ``rd.reverse("cold")`` treats "cold" as a description. The other arguments override the engine's settings
        for this call.

        :param text: A word, phrase or description.
        :returns: The result, its ``mode`` saying which lookup ran.
        :raises ValueError: If ``text`` is blank or a setting is out of range.
        :raises NotImplementedError: If ``text`` uses query syntax (``${…}``, ``-{…}``, ``&{…}``), not supported yet.
        """
        words = _normalized(text)
        lang = input_lang or self.input_lang
        if not any(operator in words for operator in OPERATORS):
            term = self._language(lang).pack.find(words)
            if term is not None:
                groups = self._similar(lang, term, output_lang, None, dims, rarity, min_score, limit)
                return Result("define", entry=self._entry(lang, term, text), similar=tuple(groups))
            if " " not in words:
                suggestions = self.spell(words, input_lang=lang, limit=SPELL_LIMIT if limit is None else limit)
                return Result("spell", word=words, suggestions=tuple(suggestions))
        target = output_lang or self.output_lang or lang
        return self.reverse(
            words, input_lang=lang, output_lang=target, dims=dims, rarity=rarity, min_score=min_score, limit=limit
        )

    def reverse(
        self,
        query: str,
        *,
        input_lang: str | None = None,
        output_lang: str | None = None,
        dims: int | None = None,
        rarity: float | None = None,
        min_score: float | None = None,
        limit: int | None = None,
    ) -> Result:
        """
        Find the words that best match a description.

        Each word is scored by its closest definition, so a word with many meanings matches through whichever
        one fits. Definitions sharing words with the description score higher, as do words of the kind described
        ("to …" → a verb; English descriptions only). The other arguments override the engine's settings for this
        call.

        :param query: Description of the concept, in any language the model reads.
        :param input_lang: Language of ``query``, used only to guess the kind of word described; ``None`` means the
            engine's ``input_lang``.
        :param output_lang: Language of the words returned; ``None`` means the engine's ``output_lang``, else
            ``input_lang``.
        :returns: Matches by descending score.
        :raises ValueError: If ``query`` is blank or a setting is out of range.
        :raises NotImplementedError: If ``query`` uses query syntax (``${…}``, ``-{…}``, ``&{…}``), not
            supported yet.
        """
        dims, rarity, limit = self._settings(dims, rarity, limit)
        text = _normalized(query)
        if any(operator in text for operator in OPERATORS):
            raise NotImplementedError("query syntax (${…}, -{…}, &{…}) is not supported yet")
        lang = input_lang or self.input_lang
        language = self._language(output_lang or self.output_lang or lang)
        hits = language.index.search(
            self._embed_query(text),
            dims=dims,
            rarity=rarity,
            limit=limit,
            min_score=self.min_score if min_score is None else min_score,
            boost=language.wording.boost(text, lang),
        )
        return Result("reverse", matches=tuple(_match(language.pack, hit) for hit in hits))

    def define(self, term: str, *, input_lang: str | None = None) -> Entry:
        """
        Look up a term's dictionary entry.

        :param term: A word or phrase; an inflected or variant spelling gives its base form's entry ("dogs" →
            "dog"). An exact-case match is preferred, then any case.
        :param input_lang: Language of ``term``; ``None`` means the engine's ``input_lang``.
        :returns: The entry.
        :raises TermNotFoundError: If the term is unknown; it carries spelling suggestions.
        """
        lang = input_lang or self.input_lang
        return self._entry(lang, self._find(lang, term), term)

    def similar(
        self,
        term: str,
        *,
        input_lang: str | None = None,
        output_lang: str | None = None,
        sense: int | None = None,
        dims: int | None = None,
        rarity: float | None = None,
        min_score: float | None = None,
        limit: int | None = None,
    ) -> list[SimilarGroup]:
        """
        Thesaurus: terms whose definitions are closest in meaning to each sense of ``term``. They are similar in
        meaning, not guaranteed synonyms.

        With ``output_lang`` different from ``input_lang``, the terms come from that language's pack: candidate
        translations (both packs must be installed). :meth:`translate` is the same method under that name.

        :param term: A word or phrase, resolved as by :meth:`define`.
        :param input_lang: Language of ``term``; ``None`` means the engine's ``input_lang``.
        :param output_lang: Language of the terms returned; ``None`` means the engine's ``output_lang``, else
            ``input_lang``.
        :param sense: Only this sense, by its position in the entry's senses; ``None`` means every sense.
        :returns: One group per sense, in dictionary order; ``term`` itself is left out.
        :raises TermNotFoundError: If the term is unknown.
        :raises IndexError: If ``sense`` is out of range.
        :raises ValueError: If a setting is out of range.
        """
        lang = input_lang or self.input_lang
        return self._similar(lang, self._find(lang, term), output_lang, sense, dims, rarity, min_score, limit)

    translate = similar

    def spell(
        self, word: str, *, input_lang: str | None = None, max_distance: int = 2, limit: int = SPELL_LIMIT
    ) -> list[Suggestion]:
        """
        Suggest known spellings close to ``word``, ignoring case: fewest edits first, then most common. Catches
        misspelt words, not real words used wrongly ("their" for "there").

        :param word: The word to check.
        :param input_lang: Language of ``word``; ``None`` means the engine's ``input_lang``.
        :param max_distance: Most edits a suggestion may be away.
        :param limit: Maximum number of suggestions.
        :returns: Suggestions, closest first; a known word comes first, at distance 0.
        :raises ValueError: If ``word`` is blank, ``max_distance`` is negative or ``limit`` is below 1.
        """
        if max_distance < 0 or limit < 1:
            raise ValueError(f"need max_distance >= 0 and limit >= 1, got {max_distance!r} and {limit!r}")
        suggestions = self._language(input_lang or self.input_lang).speller.suggest(
            _normalized(word), max_distance, limit
        )
        return [Suggestion(term, distance, frequency) for term, distance, frequency in suggestions]

    def close(self) -> None:
        """Release loaded packs and the model. The engine reloads them if used again."""
        for language in self._languages.values():
            language.pack.close()
        self._languages.clear()
        self._embedder = None
        self._embed_query.cache_clear()

    def __contains__(self, term: object) -> bool:
        """:returns: Whether ``term`` is a known term, or an inflected or variant spelling of one."""
        if not isinstance(term, str) or not term.strip():
            return False
        return self._language(self.input_lang).pack.find(_normalized(term)) is not None

    def __getitem__(self, key: str | tuple[str, str]) -> Entry:
        """
        :param key: A term, or a ``(term, language)`` pair.
        :returns: Its entry, as :meth:`define` gives it.
        :raises TermNotFoundError: If the term is unknown; it is also a :class:`KeyError`.
        """
        term, lang = key if isinstance(key, tuple) else (key, None)
        return self.define(term, input_lang=lang)

    def __len__(self) -> int:
        """:returns: Number of terms (base forms) in the ``input_lang`` dictionary."""
        return self._language(self.input_lang).pack.manifest.counts["terms"]

    def __iter__(self) -> Iterator[str]:
        """:returns: The ``input_lang`` dictionary's terms (base forms), alphabetically, read lazily."""
        return self._language(self.input_lang).pack.terms()

    def __bool__(self) -> bool:
        """Always true, so ``if rd:`` never loads the word list to count it."""
        return True

    def __repr__(self) -> str:
        return (
            f"Engine(input_lang={self.input_lang!r}, output_lang={self.output_lang!r}, dims={self.dims}, "
            f"rarity={self.rarity}, min_score={self.min_score}, limit={self.limit})"
        )

    def __enter__(self) -> Self:
        """:returns: This engine."""
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        """Close the engine (see :meth:`close`)."""
        self.close()

    def _language(self, lang: str) -> "_Language":
        if lang not in self._languages:
            directory = storage.pack_dir(self.data_dir, lang)
            if not (directory / MANIFEST).is_file():
                if self.offline:
                    raise NotInstalledError(lang, directory)
                installer.install_pack(self.data_dir, lang)
            self._languages[lang] = _Language(Pack(directory, lang=lang, model=MODEL_ID))
        return self._languages[lang]

    def _find(self, lang: str, text: str) -> int:
        words = _normalized(text)
        term = self._language(lang).pack.find(words)
        if term is None:
            hints = self.spell(words, input_lang=lang, limit=SPELL_HINTS) if " " not in words else []
            raise TermNotFoundError(words, lang, tuple(hints))
        return term

    def _entry(self, lang: str, term: int, query: str) -> Entry:
        pack = self._language(lang).pack
        text, ipa, senses = pack.entry(term)
        form_of = tuple(base for base in pack.bases(_normalized(query)) if base != text)
        return Entry(text, query, lang, tuple(Sense(gloss, pos, tags) for _, gloss, pos, tags in senses), ipa, form_of)

    def _similar(
        self,
        lang: str,
        term: int,
        output_lang: str | None,
        sense: int | None,
        dims: int | None,
        rarity: float | None,
        min_score: float | None,
        limit: int | None,
    ) -> list[SimilarGroup]:
        dims, rarity, limit = self._settings(dims, rarity, limit)
        source = self._language(lang).pack
        senses = source.entry(term)[2]
        if sense is not None:
            senses = [senses[sense]]  # IndexError when out of range, as for a list
        target_lang = output_lang or self.output_lang or lang
        target = self._language(target_lang)
        rows = np.asarray(source.vectors[[definition for definition, *_ in senses]], np.float32)
        excluded = term if target_lang == lang else None
        found = target.index.search_many(
            truncate(rows, rows.shape[1]),  # the senses' own vectors are the queries: no model call
            dims=dims,
            rarity=rarity,
            limit=limit + (excluded is not None),
            min_score=self.min_score if min_score is None else min_score,
        )
        return [
            SimilarGroup(
                Sense(gloss, pos, tags),
                tuple(_match(target.pack, hit) for hit in hits if hit.term != excluded)[:limit],
            )
            for (_, gloss, pos, tags), hits in zip(senses, found, strict=True)
        ]

    def _settings(self, dims: int | None, rarity: float | None, limit: int | None) -> tuple[int, float, int]:
        dims = self.dims if dims is None else dims
        rarity = self.rarity if rarity is None else rarity
        limit = self.limit if limit is None else limit
        _check(dims, rarity, limit)
        return dims, rarity, limit

    def _embed_uncached(self, text: str) -> Floats:
        if self._embedder is None:
            if not self.offline:
                installer.install_model(self.data_dir)
            self._embedder = Embedder(storage.model_dir(self.data_dir), low_memory=self.low_memory)
        return self._embedder.query(text)


class _Language:
    """An open pack, plus the structures built from it on first need (only reverse and similar search)."""

    def __init__(self, pack: Pack) -> None:
        self.pack = pack

    @cached_property
    def index(self) -> Index:
        return Index(self.pack)

    @cached_property
    def wording(self) -> Wording:
        return Wording(self.pack)

    @cached_property
    def speller(self) -> Speller:
        words = self.pack.single_words()
        frequencies = self.pack.frequencies()[np.array([term for _, term, _ in words], np.int64)]  # forms: their base's
        return Speller([word for word, _, _ in words], frequencies.tolist(), [own for _, _, own in words])


def _match(pack: Pack, hit: Hit) -> Match:
    term, definition, pos, tags = pack.describe(hit.term, hit.definition)  # only returned hits touch the database
    return Match(term, hit.score, Sense(definition, pos, tags))


def _normalized(text: str) -> str:
    words = " ".join(text.split())
    if not words:
        raise ValueError("text is blank")
    return words


def _check(dims: int, rarity: float, limit: int) -> None:
    if dims not in ALLOWED_DIMS:
        raise ValueError(f"dims must be one of {ALLOWED_DIMS}, got {dims!r}")
    if not -1 <= rarity <= 1:
        raise ValueError(f"rarity must be between -1 and 1, got {rarity!r}")
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit!r}")
