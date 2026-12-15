"""
ABOUT: Packaging hook. The repository keeps one README.md and LICENSE.md, at its root; hatchling only packages
files inside this project folder, so building from a checkout copies both in first (they are gitignored here).
An sdist already carries the copies, so building from one changes nothing.
"""

import shutil
from pathlib import Path
from typing import Any

from hatchling.metadata.plugin.interface import MetadataHookInterface

README, LICENSE = "README.md", "LICENSE.md"


class CustomMetadataHook(MetadataHookInterface):
    def update(self, metadata: dict[str, Any]) -> None:
        project = Path(self.root).resolve()
        repository = project.parent
        if (repository / "library").resolve() == project:  # a checkout, not an unpacked sdist
            for name in (README, LICENSE):
                shutil.copy2(repository / name, project / name)
        metadata["readme"] = README
        metadata["license-files"] = [LICENSE]
