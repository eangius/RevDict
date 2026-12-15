"""Exceptions raised by revdict. Catch :class:`Error` to handle all of them."""

from pathlib import Path

from revdict.results import Suggestion


class Error(Exception):
    """Base class of every error revdict raises on purpose."""


class NotInstalledError(Error):
    """
    Data that a call needs (a language pack or the embedding model) is not in the data folder.

    :ivar lang: Language code of the missing pack, or ``None`` when the embedding model is missing.
    :ivar path: Where the data was expected.
    """

    def __init__(self, lang: str | None, path: Path) -> None:
        self.lang = lang
        self.path = path
        what = f"language pack {lang!r}" if lang else "embedding model"
        super().__init__(f"{what} is not installed at {path}")


class PackError(Error):
    """A language pack is corrupt, incomplete, or incompatible with this version of revdict."""


class DownloadError(Error):
    """
    Data could not be downloaded: no compatible release exists, the network failed, or a download did not match
    its pinned checksum. Nothing partial is left installed.
    """


class TermNotFoundError(Error, KeyError):
    """
    A term is not in the dictionary (also a :class:`KeyError`, as ``engine[term]`` raises it).

    :ivar term: The text looked up.
    :ivar lang: Language code of the dictionary.
    :ivar suggestions: Close known spellings, closest first.
    """

    def __init__(self, term: str, lang: str, suggestions: tuple[Suggestion, ...] = ()) -> None:
        self.term = term
        self.lang = lang
        self.suggestions = suggestions
        super().__init__(term)

    def __str__(self) -> str:
        hint = f"; did you mean {', '.join(s.term for s in self.suggestions)}?" if self.suggestions else ""
        return f"{self.term!r} is not in the {self.lang!r} dictionary{hint}"
