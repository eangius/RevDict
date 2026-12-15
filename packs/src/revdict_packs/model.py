"""
ABOUT: The pinned embedding model for building and evaluating packs, installed by the library's own installer
into the build workspace, so packs are built with exactly the model files users download.
"""

from pathlib import Path

from revdict import installer, storage
from revdict_packs import BUILD_DIR


def model_folder() -> Path:
    """
    Download and convert the pinned model, once.

    :returns: Folder holding :data:`revdict.embed.INSTALLED_FILES`, as :class:`revdict.embed.Embedder` expects.
    :raises revdict.DownloadError: If a download fails or mismatches its pinned sha256.
    """
    installer.install_model(BUILD_DIR)
    return storage.model_dir(BUILD_DIR)
