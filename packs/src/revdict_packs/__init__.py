"""Build-time tooling that builds and evaluates revdict language packs (see ``python -m revdict_packs --help``)."""

import logging
from pathlib import Path

log = logging.getLogger(__name__)  # the one logger for all package output; configured only by the CLI

PACKS_DIR = Path(__file__).resolve().parents[2]  # the `packs/` project root, holding `langs/` and `build/`
BUILD_DIR = PACKS_DIR / "build"  # gitignored workspace: per-build outputs and the embedding cache
DOWNLOADS_DIR = BUILD_DIR / "downloads"  # source data, model files and eval sets, shared by all builds
