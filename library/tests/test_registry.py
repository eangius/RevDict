import hashlib
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest

from revdict.pack import Pack
from revdict.registry import Index, Release, write_archive


# A release archive unpacks to a pack that verifies, plus its licence and attribution.
def test__archive_unpacks_to_a_verified_pack_with_licence(tmp_path: Path, write_random_pack) -> None:
    write_random_pack(tmp_path / "pack", seed=3)
    entry = write_archive(tmp_path / "pack", tmp_path / "out", version=2)
    archive = tmp_path / "out" / Release.archive_name("xx", 2)

    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path / "unpacked", filter="data")
    with Pack(tmp_path / "unpacked") as pack:
        pack.verify()
    assert "creativecommons.org/licenses/by-sa/4.0" in (tmp_path / "unpacked" / "LICENSE").read_text()
    assert "version 2" in (tmp_path / "unpacked" / "ATTRIBUTION").read_text()
    assert entry.sha256 == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert (tmp_path / "out" / f"{archive.name}.sha256").read_text().split() == [entry.sha256, archive.name]
    assert (entry.lang, entry.version, entry.size) == ("xx", 2, archive.stat().st_size)


# The same pack files always give the same archive bytes.
def test__archive_is_reproducible(tmp_path: Path, write_random_pack) -> None:
    write_random_pack(tmp_path / "pack", seed=5)
    first = write_archive(tmp_path / "pack", tmp_path / "a", version=1)
    (tmp_path / "pack" / "vectors.npy").touch()  # a newer mtime must not matter
    assert write_archive(tmp_path / "pack", tmp_path / "b", version=1) == first


# The registry lists each version once, sorted, never changes a released one and only grows.
def test__registry_versions_are_immutable_and_only_grow() -> None:
    entry = Release("en", 2, 1, "model", "https://example.org/a", "aa", 10)
    index = Index().add(entry).add(replace(entry, lang="de")).add(replace(entry, version=3)).add(entry)
    assert [(e.lang, e.version) for e in index.entries] == [("de", 2), ("en", 2), ("en", 3)]
    assert Index.loads(index.dumps()) == index
    with pytest.raises(ValueError, match="already released"):
        index.add(replace(entry, sha256="bb"))
    with pytest.raises(ValueError, match="only grow"):
        index.add(replace(entry, version=1))
