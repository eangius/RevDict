"""Offline multilingual reverse dictionary: describe a concept, get the word."""

from importlib.metadata import version

from revdict.engine import Engine
from revdict.errors import DownloadError, Error, NotInstalledError, PackError, TermNotFoundError
from revdict.installer import download, installed, remove
from revdict.results import Entry, Match, Result, Sense, SimilarGroup, Suggestion

__version__: str = version(__name__)
__all__ = [  # noqa: RUF022 -- reading order, not sorted: the API docs list them this way
    "Engine",
    "Result",
    "Match",
    "Sense",
    "Entry",
    "SimilarGroup",
    "Suggestion",
    "download",
    "installed",
    "remove",
    "Error",
    "DownloadError",
    "NotInstalledError",
    "PackError",
    "TermNotFoundError",
]
