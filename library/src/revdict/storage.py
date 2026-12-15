"""
ABOUT: where library persists its embedding model & the language pack data,
outside the installed package.

Layout of a data folder::

    <root>/models/<MODEL_SLUG>/   model.onnx, model.onnx.data (its weights), tokenizer.json
    <root>/packs/<lang>/          one language pack (see revdict.pack)
"""

import os
import sys
from pathlib import Path

from revdict.embed import MODEL_SLUG

HOME_VARIABLE = "REVDICT_HOME"  # environment variable overriding the per-user default


def root(explicit: Path | str | None = None) -> Path:
    """
    Resolve the data folder: ``explicit`` > ``$REVDICT_HOME`` > the platform's per-user data folder.

    :param explicit: Folder chosen by the caller, if any.
    :returns: Folder path; it may not exist yet.
    """
    if explicit is not None:
        return Path(explicit).expanduser()
    if configured := os.environ.get(HOME_VARIABLE):
        return Path(configured).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "revdict"


def packs_dir(data_root: Path) -> Path:
    """:returns: Folder holding one sub-folder per installed language pack under ``data_root``."""
    return data_root / "packs"


def pack_dir(data_root: Path, lang: str) -> Path:
    """:returns: Folder of the ``lang`` pack under ``data_root``."""
    return packs_dir(data_root) / lang


def model_dir(data_root: Path) -> Path:
    """:returns: Folder of the pinned embedding model under ``data_root``."""
    return data_root / "models" / MODEL_SLUG
