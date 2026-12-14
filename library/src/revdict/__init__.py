"""Offline multilingual reverse dictionary: describe a concept, get the word."""

from importlib.metadata import version

from revdict.engine import Engine
from revdict.errors import Error, NotInstalledError, PackError
from revdict.results import Match, Result, Sense

__version__: str = version(__name__)
__all__ = [
    "Engine",
    "Error",
    "Match",
    "NotInstalledError",
    "PackError",
    "Result",
    "Sense",
]
