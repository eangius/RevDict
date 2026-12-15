# Installation

revdict has two parts: the Python package (code only; it depends on numpy, onnxruntime and tokenizers) and its
data: an embedding model shared by all languages, plus one pack per language. The data downloads by itself the
first time you use a language.

## Requirements

- Python 3.11 or newer.
- For English: about 1.1 GB of disk (Spanish or French add about 120 MB each), and 1 GB of RAM in use (about 1.4 GB briefly, while the model installs).
  No GPU needed.
- Network access the first time you use a language; none after that.

## Install the package

revdict is not on PyPI yet. Install it from GitHub:

```sh
pip install "git+https://github.com/eangius/RevDict#subdirectory=library"
```

The `#subdirectory=library` part is required: the package lives in the `library/` folder of the repository.

## Language data

```{note}
Language packs are not released yet, so downloads fail with {class}`revdict.DownloadError` for now. Until
then, build a pack yourself (see *Build your own packs* below).
```

The first lookup in a language downloads what is missing, then works offline:

| Data | Download | On disk | Source |
|---|---|---|---|
| Embedding model, once | 625 MB | 625 MB | [Qwen3-Embedding-0.6B](https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX) at a pinned revision |
| English pack (`en`) | 324 MB | 432 MB | [GitHub Releases](https://github.com/eangius/RevDict/releases) |
| Spanish pack (`es`) | 94 MB | 122 MB | [GitHub Releases](https://github.com/eangius/RevDict/releases) |
| French pack (`fr`) | 91 MB | 116 MB | [GitHub Releases](https://github.com/eangius/RevDict/releases) |

Every file is checked against a pinned checksum; nothing is installed unless the whole download succeeds.

To download ahead of time (e.g. in a container image), or to update a pack to its newest release, run
`revdict download en` or {func}`revdict.download`; an engine never updates a pack by itself.
`offline=True` forbids downloads: missing data then raises {class}`revdict.NotInstalledError`.

## Where data is kept

revdict keeps its data in the first of these that is set:

1. The `data_dir` argument: `revdict.Engine("en", data_dir="/path/to/data")`.
2. The `REVDICT_HOME` environment variable.
3. A `revdict` folder in your user's application-data directory, e.g. `~/Library/Application Support/revdict`
   on macOS, `~/.local/share/revdict` on Linux, `%LOCALAPPDATA%\revdict` on Windows.

```sh
revdict list          # installed languages
revdict remove en     # delete a pack; the model is kept
```

To uninstall everything, delete that folder and run `pip uninstall revdict`.

## Build your own packs

See [CONTRIBUTING.md](https://github.com/eangius/RevDict/blob/main/CONTRIBUTING.md#building-lang-packs): a sample
English pack builds in minutes, the full one in about 2.6 hours on a laptop CPU.
