import functools
import threading
from collections.abc import Callable, Iterator
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from revdict import installer, registry
from revdict.embed import MODEL_DIMS, MODEL_ID
from revdict.pack import Lexicon, Sense, Term, truncate, write_pack

WritePack = Callable[..., tuple[Lexicon, np.ndarray]]
UNREACHABLE = "http://127.0.0.1:9"  # discard port: connections are refused at once


@pytest.fixture(autouse=True)
def no_real_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never reach GitHub or Hugging Face; download tests point these at a local server instead."""
    monkeypatch.setattr(registry, "INDEX_URL", f"{UNREACHABLE}/index.json")
    monkeypatch.setattr(installer, "MODEL_URL", f"{UNREACHABLE}/{{file}}")


@pytest.fixture
def write_random_pack() -> WritePack:
    """Factory writing a random pack (terms sharing definitions, random frequencies) and returning its inputs."""

    def write(
        directory: Path,
        *,
        seed: int = 0,
        terms: int = 40,
        definitions: int = 60,
        lang: str = "xx",
        model: str = MODEL_ID,
    ) -> tuple[Lexicon, np.ndarray]:
        rng = np.random.default_rng(seed)
        senses = [
            Sense(term, int(definition), "noun")
            for term in range(terms)
            for definition in sorted(set(rng.integers(0, definitions, rng.integers(1, 4))))
        ]
        lexicon = Lexicon(
            terms=[Term(f"t{i:03}", float(10 ** rng.uniform(-9, -2))) for i in range(terms)],
            definitions=[f"definition {i}" for i in range(definitions)],
            senses=senses,
            spellings=[],
        )
        vectors = truncate(rng.normal(size=(definitions, MODEL_DIMS)), MODEL_DIMS)
        write_pack(directory, lexicon, vectors, lang=lang, model=model, sources={})
        return lexicon, vectors

    return write


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[Path, str]]:
    """A real local HTTP server over a temporary folder: (folder, base URL)."""
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield tmp_path, f"http://127.0.0.1:{server.server_address[1]}"
        server.shutdown()
