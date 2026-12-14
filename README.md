# RevDict

Offline multilingual reverse dictionary lookup. Describe a concept, get the best word.

| Path | Contents |
|---|---|
| `library/` | `revdict` Python package |
| `packs/` | Builder and evaluation for the downloadable language packs (not published) |
| `docs/` | User documentation (GitHub Pages) |
| `notebooks/` | Colab demo |
| `design/` | Design notes |

## Status

Early development: the English language pack builds and evaluates, but the lookup API is not written yet.

## Getting Started

1. Install from public source
    ```bash
    pip install "git+https://github.com/eangius/RevDict#subdirectory=library"
    ```

The embedding model & language packs will download on first use (not implemented yet).

## Contributing

Running the tests, building a language pack and adding a language: see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Code: MIT ([LICENSE.md](LICENSE.md)). Language packs: CC BY-SA 4.0, derived from Wiktionary.
