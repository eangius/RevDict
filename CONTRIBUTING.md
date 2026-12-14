# Contributing

Everything runs from the repo root with [uv](https://docs.astral.sh/uv/).


## Project Setup

```sh
uv sync --all-packages;      # .venv libs, data & dev tools.
uv run pre-commit install;   # lint, format, type and lock checks on every commit
```

## Running Tests

```sh
uv run pytest;                 # everything
uv run pytest -m "not slow";   # fast unit tests
```


## Building Docs

The API docs site is built by [Sphinx](https://www.sphinx-doc.org/) from `docs/` and the library's reST
docstrings, and deployed to GitHub Pages by `.github/workflows/docs.yml` on every push to `main` (pull requests
only build it).

```sh
uv run --only-group docs sphinx-build -W --keep-going -b html docs docs/_build/html;   # open docs/_build/html/index.html
```

`-W` turns warnings into errors, including cross-references that don't resolve, so fix them rather than
relaxing the flag. The API page lists whatever `revdict.__all__` exports; new public symbols appear there
without editing `docs/`.


## Building Lang Packs

A pack is built in four cached steps. Outputs go to `packs/build/<lang>/` (gitignored), so a re-run skips
finished steps and an interrupted embedding run resumes where it stopped.

| Step | Does | Output |
|---|---|---|
| `lexicon` | downloads the Wiktionary extract; keeps glossed senses of words [wordfreq](https://github.com/rspeer/wordfreq) knows; stores identical definitions once | `lexicon.sqlite`, `sources.json` |
| `embed` | downloads the pinned embedding model; embeds every definition once, full length | `embeddings.npy` (float16) |
| `eval` | scores candidate vector reductions on the language's evaluation set, if it has one | `eval.json` |
| `assemble` | reduces the vectors and writes the distributable pack | `pack/` |

```sh
uv run python -m revdict_packs all en --sample 5000;   # quick end-to-end run on a sample (minutes)
uv run python -m revdict_packs all en;                 # full build (hours)
uv run python -m revdict_packs eval en;                # a single step; missing earlier steps run first
uv run python -m revdict_packs install en;             # copy the built pack + model where revdict.Engine finds them
```

`install` (not part of `all`) writes to the revdict data folder: `$REVDICT_HOME` if set, else the per-user one
(e.g. `~/Library/Application Support/revdict` on macOS). It stands in for downloading until packs are released.

**Sample builds** (`--sample N`) keep N random terms (fixed seed) plus the language's `probes` and evaluation
target words, in `packs/build/<lang>-sample<N>/`. Use them to try changes; scores on a sample are optimistic
because there are fewer competing words. A sample is drawn from the full lexicon, so the first one still
downloads the full Wiktionary extract (3.2 GB for English), but it skips the full embedding run.

**Full builds** are CPU-only and dominated by embedding. English, measured on an Apple M3 Pro (12 cores):

| | |
|---|---|
| definitions | 517k |
| time | ~2.6 h (56 definitions/s) |
| disk | ~6.5 GB (downloads 3.9 GB, embedding cache 1 GB, build outputs 1.5 GB) |
| pack | 432 MB uncompressed |

The embedder deliberately embeds one text per model call: the int8 model shares one quantisation scale per
batch, so batching would make each vector depend on its neighbours. Don't batch it to go faster.

**Reproducibility.** Downloads are pinned by sha256 where possible, sampling uses a fixed seed, and the same
inputs in the same environment give byte-identical packs. Different SQLite versions write different bytes for
the same content, so build release packs in one pinned environment.


## Adding a language

1. Check that [kaikki.org](https://kaikki.org/dictionary/) has a Wiktionary extract for it and that wordfreq
   supports the language code.
2. Create `packs/langs/<lang>/pack.toml` (the folder name is the language code):

   ```toml
   source = "https://kaikki.org/dictionary/<Language>/kaikki.org-dictionary-<Language>.jsonl"
   probes = ["…"]        # words every sample build keeps, for the acceptance tests
   # eval = "hill2016"   # optional: an evaluation set known to revdict_packs.evaluate.EVAL_SETS
   ```

3. Add acceptance tests in `packs/langs/<lang>/tests/`, using `packs/langs/en/tests/` as the model. Mark tests
   that need a built pack `@pytest.mark.slow`.
4. Build on a sample, run its acceptance tests, then build in full. Acceptance tests use
   `packs/build/<lang>/pack` and skip when it's missing; point them at a sample with
   `REVDICT_PACK=packs/build/<lang>-sample<N>/pack uv run pytest packs/langs/<lang>`.

Folders under `packs/langs/` hold data and tests only, no code; anything language-specific the builder needs
belongs in `pack.toml`.

**Limits today:** definitions must come from a kaikki.org extract (the builder reads only that format), and
every pack must use the same embedding model and vector reduction, or cross-language lookups break.
