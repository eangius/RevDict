# Contributing


## Project Setup
Everything runs from the repo root with [uv](https://docs.astral.sh/uv/).

```sh
uv sync --all-packages;      # .venv libs, data & dev tools.
uv run pre-commit install;   # lint, format, type and lock checks on every commit
```

## Running Tests
Can validate various parts of the system:

```sh
uv run pytest;                 # everything
uv run pytest -m "not slow";   # fast unit tests
uv run pytest packs/tests/test_acceptance.py;   # acceptance tests on sample builds
```


## Building Docs

Generate live API [documentation]([Sphinx](https://www.sphinx-doc.org/)) deployed as github pages

```sh
uv run --only-group docs \
  sphinx-build -W \
  --keep-going -b \
  html docs docs/_build/html;
```



## Publishing the Package
Bump `version` in `library/pyproject.toml`, merge to `main`, then publish a GitHub release tagged `v<version>`:
`.github/workflows/publish.yml` tests, builds and uploads it to [PyPI](https://pypi.org/project/revdict/).
PyPI versions are permanent, so a version can't be re-uploaded.



## Packaging Languages
Steps are cached in `packs/build/<lang>/`, so re-runs resume where they stopped:

```sh
uv run revdict-packs build_all en;  # full expensive build (hours)
uv run revdict-packs install en;    # use the built pack locally; add --sample 5000 for the trial one
uv run revdict-packs quality en;    # measure accuracy of the full build
uv run revdict-packs release en;    # archive the full build for publishing
```


## Adding a language
1. Check that [kaikki.org](https://kaikki.org/dictionary/) and [wordfreq](https://github.com/rspeer/wordfreq)
   both support it.
2. Create `packs/langs/<lang>/pack.toml`, named by language code:

   ```toml
   source = "https://kaikki.org/dictionary/<Language>/kaikki.org-dictionary-<Language>.jsonl"
   version = 1
   gloss_language = "en"         # needs the full English build first

   [examples]                    # known answers for the acceptance tests
   inflections = [["…", "…"]]    # [spelling, base term]
   misspellings = [["…", "…"]]   # [misspelling, intended word]
   synonyms = [["…", "…"]]       # [term, a similar word]
   descriptions = [["…", "…"]]   # [description, word]
   translations = [["…", "…"]]   # [English example word, its translation]
   ```

3. Build and test a sample, then build in full:

   ```sh
   uv run revdict-packs build_all <lang> --sample 5000;
   REVDICT_SAMPLE=5000 uv run pytest packs/tests/test_acceptance.py;
   uv run revdict-packs build_all <lang>;
   ```
