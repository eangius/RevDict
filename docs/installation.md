# Installation

revdict has two parts: the Python package (code only; it depends on numpy, onnxruntime and tokenizers) and its
data: an embedding model plus one pack per language. A lookup needs both.

## Requirements

- Python 3.11 or newer, on Linux, macOS or Windows.
- Disk: ~0.6 GB for the embedding model, shared by all languages, plus ~430 MB for the English pack.
- Memory: about 1.4 GB of RAM with the English pack and the model loaded (measured on macOS).
- A CPU is enough; no GPU is used.

## Install the package

revdict is not on PyPI yet. Install it from GitHub:

```sh
pip install "git+https://github.com/eangius/RevDict#subdirectory=library"
```

or add it to a [uv](https://docs.astral.sh/uv/) project:

```sh
uv add "git+https://github.com/eangius/RevDict#subdirectory=library"
```

The `#subdirectory=library` part is required: the package lives in the `library/` folder of the repository.

## Install language data

```{note}
Automatic downloads are not available yet. Until language packs are released, build them from the
repository as below.
```

Clone the repository and build a pack. Each build step caches its output, so an interrupted run resumes
where it stopped.

```sh
git clone https://github.com/eangius/RevDict && cd RevDict
uv sync --all-packages

uv run python -m revdict_packs install en --sample 5000   # quick: 5,000 random words
uv run python -m revdict_packs install en                 # full: every English word
```

| Build | Time | Notes |
|---|---|---|
| `--sample 5000` | minutes | To try revdict out; most words are missing. Still downloads the 3.2 GB Wiktionary extract. |
| full | ~2.6 h | Measured on an Apple M3 Pro (12 cores); needs ~6.5 GB of disk while building. |

`install` copies the pack and the embedding model into the data folder below, where revdict finds them.

## Where data is kept

revdict looks for its data in the first of these that is set:

1. The `data_dir` argument: `revdict.Engine("en", data_dir="/path/to/data")`.
2. The `REVDICT_HOME` environment variable.
3. The per-user data folder:

| Platform | Folder |
|---|---|
| Linux | `$XDG_DATA_HOME/revdict`, else `~/.local/share/revdict` |
| macOS | `~/Library/Application Support/revdict` |
| Windows | `%LOCALAPPDATA%\revdict` |

To uninstall, delete that folder and run `pip uninstall revdict`.

## Check the install

```python
import revdict

print(revdict.__version__)
print(revdict.Engine("en").reverse("the smell of earth after rain", limit=1).matches[0].term)
```

```text
0.1.0.dev0
petrichor
```

If the data is missing, this raises {class}`revdict.NotInstalledError`, whose message names the folder it
looked in.
