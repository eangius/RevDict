import hashlib
import os
from pathlib import Path

import pytest

from revdict_packs.files import fetch


# Downloads failing their sha256 leave nothing behind; verified ones are reused, not re-fetched.
def test__fetch_keeps_only_verified_downloads(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(os.urandom(3 << 20))
    expected = hashlib.sha256(source.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="sha256"):
        fetch(source.as_uri(), tmp_path / "bad.bin", "0" * 64)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["source.bin"]  # nothing partial looks cached

    dest = tmp_path / "good.bin"
    assert fetch(source.as_uri(), dest, expected) == expected
    source.unlink()
    assert fetch(source.as_uri(), dest) == expected  # reused, not re-downloaded
