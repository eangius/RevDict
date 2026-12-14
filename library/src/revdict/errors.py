"""Exceptions raised by revdict. Catch :class:`RevdictError` to handle all of them."""

from pathlib import Path


class RevdictError(Exception):
    """Base class of every error revdict raises on purpose."""


class NotInstalledError(RevdictError):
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


class PackError(RevdictError):
    """A language pack is corrupt, incomplete, or incompatible with this version of revdict."""
