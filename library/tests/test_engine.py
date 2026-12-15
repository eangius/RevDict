import gc
import warnings
from pathlib import Path

import pytest

import revdict
from revdict import storage


# Settings outside the supported ranges fail fast, at construction and per call.
@pytest.mark.parametrize("setting", [{"dims": 100}, {"rarity": 1.5}, {"limit": 0}])
def test__out_of_range_settings_are_rejected(tmp_path: Path, setting: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        revdict.Engine(data_dir=tmp_path, **setting)
    with pytest.raises(ValueError):
        revdict.Engine(data_dir=tmp_path).reverse("a dog", **setting)


# Blank queries and not-yet-supported query syntax fail before any data loads.
@pytest.mark.parametrize(("query", "error"), [("  ", ValueError), ("${fast} cat", NotImplementedError)])
def test__unusable_queries_are_rejected_before_loading_anything(tmp_path: Path, query: str, error: type) -> None:
    with pytest.raises(error):
        revdict.Engine(data_dir=tmp_path).reverse(query)


# Offline, a missing pack or model raises NotInstalledError saying which and where.
def test__missing_data_offline_names_what_and_where(tmp_path: Path, write_random_pack) -> None:
    with revdict.Engine("xx", data_dir=tmp_path, offline=True) as rd:
        with pytest.raises(revdict.NotInstalledError) as missing_pack:
            rd.reverse("a dog")
        assert (missing_pack.value.lang, missing_pack.value.path) == ("xx", storage.pack_dir(tmp_path, "xx"))

        write_random_pack(storage.pack_dir(tmp_path, "xx"))
        with pytest.raises(revdict.NotInstalledError) as missing_model:
            rd.reverse("a dog")
        assert missing_model.value.lang is None and isinstance(missing_model.value, revdict.Error)


# Packs whose vectors came from another model are refused, not silently mis-searched.
def test__packs_built_for_another_model_are_refused(tmp_path: Path, write_random_pack) -> None:
    write_random_pack(storage.pack_dir(tmp_path, "xx"), model="another-model")
    with revdict.Engine("xx", data_dir=tmp_path) as rd, pytest.raises(revdict.PackError, match="another-model"):
        rd.reverse("a dog")


# Data folder: argument > $REVDICT_HOME > per-user default.
def test__data_folder_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(storage.HOME_VARIABLE, str(tmp_path / "env"))
    assert storage.root(tmp_path / "arg") == tmp_path / "arg"
    assert storage.root() == tmp_path / "env"
    monkeypatch.delenv(storage.HOME_VARIABLE)
    assert storage.root().name == "revdict" and storage.root().is_relative_to(Path.home())


# An engine used without `with` or close() releases its packs silently when discarded.
def test__unclosed_engine_cleans_up_without_warnings(tmp_path: Path, write_random_pack) -> None:
    write_random_pack(storage.pack_dir(tmp_path, "xx"))
    rd = revdict.Engine("xx", data_dir=tmp_path, offline=True)
    with pytest.raises(revdict.NotInstalledError):  # the pack loads before the missing model is noticed
        rd.reverse("a dog")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        del rd
        gc.collect()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]
