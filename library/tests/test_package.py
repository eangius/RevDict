from importlib.metadata import version

import revdict


def test_version_matches_installed_metadata() -> None:
    assert revdict.__version__ == version("revdict")
