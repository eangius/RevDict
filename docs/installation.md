# Installation

Python 3.11 or newer. revdict is not on PyPI yet; install it from GitHub (the package lives in the repository's
`library/` folder):

```sh
pip install "git+https://github.com/eangius/RevDict#subdirectory=library"
```

## Language data

The package holds code only. The first lookup in a language downloads what it needs, checks it against pinned
checksums, and then works offline:

| Data | Download | On disk |
|---|---|---|
| [Embedding model](https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX), shared by all languages | 625 MB | 625 MB |
| English pack (`en`) | 324 MB | 432 MB |
| Spanish pack (`es`) | 94 MB | 122 MB |
| French pack (`fr`) | 91 MB | 116 MB |

Packs are [GitHub Releases](https://github.com/eangius/RevDict/releases). A lookup uses about 1 GB of memory
(1.4 GB briefly while the model installs); no GPU is needed.

To download ahead of time (e.g. in a container image) or update a pack to its newest release, run
`revdict download en`, or call {func}`revdict.download`; an engine never updates a pack by itself.
`Engine(offline=True)` never downloads.

```sh
revdict list          # installed languages
revdict remove en     # delete a pack; the model is kept
```

## Where data is kept

The first of:

1. the `data_dir` argument: `revdict.Engine("en", data_dir="/path/to/data")`;
2. the `REVDICT_HOME` environment variable;
3. a `revdict` folder in the user's data directory: `~/Library/Application Support/revdict` on macOS,
   `~/.local/share/revdict` on Linux, `%LOCALAPPDATA%\revdict` on Windows.

To uninstall everything, delete that folder and run `pip uninstall revdict`.

## Building packs

See [CONTRIBUTING.md](https://github.com/eangius/RevDict/blob/main/CONTRIBUTING.md#packaging-languages).
