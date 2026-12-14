"""Offline multilingual reverse dictionary: describe a concept, get the word."""

from importlib.metadata import version

from revdict.engine import Engine
from revdict.errors import NotInstalledError, PackError, RevdictError
from revdict.results import Match, Result, Sense

__version__: str = version(__name__)
__all__ = [
    "Engine",
    "Match",
    "NotInstalledError",
    "PackError",
    "Result",
    "RevdictError",
    "Sense",
]
