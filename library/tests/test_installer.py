import hashlib
import io
import tarfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

import revdict
from revdict import installer, registry, storage
from revdict.embed import INSTALLED_FILES
from revdict.pack import FORMAT_VERSION, Pack
from revdict.registry import Index, Release, write_archive


class Releases:
    """Local stand-in for the published data: pack archives with their registry, and the upstream model files."""

    def __init__(self, folder: Path, url: str, write_random_pack, monkeypatch: pytest.MonkeyPatch) -> None:
        self.folder, self.url, self.write_random_pack, self.index = folder, url, write_random_pack, Index()
        self.data = folder / "data"
        monkeypatch.setattr(registry, "INDEX_URL", f"{url}/index.json")
        monkeypatch.setattr(installer, "MODEL_URL", f"{url}/model/{{file}}")
        monkeypatch.setattr(installer, "MODEL_FILES", self._upstream_model())

    def pack(self, version: int, *, lang: str = "xx", format_version: int = FORMAT_VERSION) -> Release:
        """Release a random pack version and list it in the registry."""
        build = self.folder / "build" / f"{lang}-{version}"
        self.write_random_pack(build, seed=version, lang=lang)
        entry = write_archive(build, self.folder / "assets", version)
        local = f"{self.url}/assets/{entry.url.rsplit('/', 1)[-1]}"
        return self.list(replace(entry, url=local, format_version=format_version))

    def archive(self, name: str, members: dict[str, bytes], *, symlink: str | None = None) -> Release:
        """Release an arbitrary archive as pack version 1 of ``xx``, with a correct checksum."""
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:xz") as tar:
            for member, data in members.items():
                tar.addfile(replace_size(tarfile.TarInfo(member), len(data)), io.BytesIO(data))
            if symlink:
                link = tarfile.TarInfo(symlink)
                link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tar.addfile(link)
        (self.folder / name).write_bytes(buffer.getvalue())
        digest = hashlib.sha256(buffer.getvalue()).hexdigest()
        return self.list(Release("xx", 1, FORMAT_VERSION, revdict.embed.MODEL_ID, f"{self.url}/{name}", digest, 1))

    def list(self, entry: Release) -> Release:
        self.index = self.index.add(entry)
        (self.folder / "index.json").write_text(self.index.dumps())
        return entry

    def _upstream_model(self) -> dict[str, str]:
        weights = numpy_helper.from_array(np.ones((64, 64), np.float32), "w")  # big enough to externalize
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])],
            "tiny",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 64])],
            [weights],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=7)  # as the real one
        files = {"onnx/model_int8.onnx": model.SerializeToString(), "tokenizer.json": b"{}"}
        for name, data in files.items():
            (self.folder / "model" / name).parent.mkdir(parents=True, exist_ok=True)
            (self.folder / "model" / name).write_bytes(data)
        return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def replace_size(info: tarfile.TarInfo, size: int) -> tarfile.TarInfo:
    info.size = size
    return info


@pytest.fixture
def releases(served: tuple[Path, str], write_random_pack, monkeypatch: pytest.MonkeyPatch) -> Releases:
    return Releases(*served, write_random_pack, monkeypatch)


# Download installs the newest pack this revdict can read, plus the model; re-running only updates what changed.
def test__download_installs_newest_compatible_pack_and_updates(releases: Releases) -> None:
    releases.pack(1)
    newest = releases.pack(2)
    releases.pack(3, format_version=FORMAT_VERSION + 1)  # needs a newer revdict

    revdict.download("xx", data_dir=releases.data)
    assert revdict.installed(data_dir=releases.data) == ["xx"]
    assert installer._installed_entry(storage.pack_dir(releases.data, "xx")) == newest
    with Pack(storage.pack_dir(releases.data, "xx")) as pack:
        pack.verify()
    assert all((storage.model_dir(releases.data) / name).is_file() for name in INSTALLED_FILES)

    for asset in (releases.folder / "assets").iterdir():
        asset.unlink()  # current data must not be fetched again
    revdict.download("xx", data_dir=releases.data)

    update = releases.pack(4)
    revdict.download("xx", data_dir=releases.data)
    assert installer._installed_entry(storage.pack_dir(releases.data, "xx")) == update


# A download that fails its checksum leaves nothing installed and no partial files behind.
def test__corrupt_download_installs_nothing(releases: Releases) -> None:
    entry = releases.pack(1)
    releases.index = Index()
    releases.list(replace(entry, sha256="0" * 64))
    with pytest.raises(revdict.DownloadError, match="sha256"):
        revdict.download("xx", data_dir=releases.data)
    assert list(storage.packs_dir(releases.data).iterdir()) == []


# Archives may only hold plain files with plain names: no paths, parent references or links.
@pytest.mark.parametrize(
    ("members", "symlink"),
    [({"../escape": b"x"}, None), ({"sub/file": b"x"}, None), ({"manifest.json": b"{}"}, "link")],
)
def test__archives_with_paths_or_links_are_refused(
    releases: Releases, members: dict[str, bytes], symlink: str | None
) -> None:
    releases.archive("evil.tar.xz", members, symlink=symlink)
    with pytest.raises(revdict.PackError, match="unexpected archive member"):
        revdict.download("xx", data_dir=releases.data)
    assert not (releases.folder / "escape").exists() and revdict.installed(data_dir=releases.data) == []


# An unpublished registry reads as empty; a published one reads back as written.
def test__published_registry_reads_back_or_is_empty(releases: Releases) -> None:
    assert installer.published_index() == Index()
    entry = releases.pack(1)
    assert installer.published_index() == Index((entry,))


# Languages without a compatible release fail with a DownloadError that says why.
def test__unreleased_language_is_a_download_error(releases: Releases) -> None:
    releases.pack(1, lang="yy", format_version=FORMAT_VERSION + 1)
    with pytest.raises(revdict.DownloadError, match="no 'zz'"):
        revdict.download("zz", data_dir=releases.data)
    with pytest.raises(revdict.DownloadError, match="newer version of revdict"):
        revdict.download("yy", data_dir=releases.data)


# Unreachable servers raise DownloadError, so callers can catch revdict.Error alone.
def test__network_failure_is_a_download_error(tmp_path: Path) -> None:
    with pytest.raises(revdict.DownloadError, match="could not download"):
        revdict.download("xx", data_dir=tmp_path)


# An online engine downloads a missing pack on first use.
def test__engine_downloads_missing_pack_on_first_use(releases: Releases) -> None:
    releases.pack(1)
    for file in (releases.folder / "model").rglob("*.*"):
        file.unlink()  # the model then fails to download, after the pack is installed
    with revdict.Engine("xx", data_dir=releases.data) as rd, pytest.raises(revdict.DownloadError):
        rd.reverse("a dog")
    assert revdict.installed(data_dir=releases.data) == ["xx"]


# Removing deletes the pack but keeps the shared model; removing a missing pack is an error.
def test__remove_deletes_only_the_pack(releases: Releases) -> None:
    releases.pack(1)
    revdict.download("xx", data_dir=releases.data)
    revdict.remove("xx", data_dir=releases.data)
    assert revdict.installed(data_dir=releases.data) == []
    assert storage.model_dir(releases.data).is_dir()
    with pytest.raises(revdict.NotInstalledError):
        revdict.remove("xx", data_dir=releases.data)
