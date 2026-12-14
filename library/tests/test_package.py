from importlib.metadata import version

import revdict


# The package reports the same version as its installed metadata.
def test__version_matches_installed_metadata() -> None:
    assert revdict.__version__ == version("revdict")
