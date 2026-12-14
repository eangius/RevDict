# RevDict

Offline multilingual reverse dictionary lookup. Describe a concept, get the best word.

| Path | Contents |
|---|---|
| `library/` | `revdict` Python package |
| `packs/` | Builder and evaluation for the downloadable language packs (not published) |
| `docs/` | User documentation (GitHub Pages) |
| `notebooks/` | Colab demo |
| `design/` | Design notes |

## Getting Started

1. Install from public source
    ```bash
    pip install "git+https://github.com/eangius/RevDict#subdirectory=library";
    ```

The embedding models & language resources are downloaded on 1st use.
