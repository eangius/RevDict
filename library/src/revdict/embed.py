"""
ABOUT: Text sentence embedding with int8 ONNX. Shared by pack building & queries so both
sides produce comparable vectors.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from tokenizers import Tokenizer

from revdict.errors import NotInstalledError

MODEL_REPO = "onnx-community/Qwen3-Embedding-0.6B-ONNX"
MODEL_REVISION = "c25a394dd583836952667c12f008335071b3f43d"
MODEL_FILES = {  # repo path -> sha256 (None: small, not pinned by hash)
    "onnx/model_int8.onnx": "6d0ea863f78b4a84afa3c7fcba1ec341572b5e28121aef77b7092b1dfdf679c7",
    "tokenizer.json": None,
}
MODEL_ID = f"{MODEL_REPO}@{MODEL_REVISION[:12]}/model_int8"
MODEL_SLUG = MODEL_ID.replace("/", "_")  # MODEL_ID as one folder name
MODEL_DIMS = 1024  # width of the model's output vectors, before any pack reduction
QUERY_TASK = "Given a description of a concept, retrieve the dictionary definitions of the word it describes"

Floats = npt.NDArray[np.float32]


class Embedder:
    """
    Unit-length :data:`MODEL_DIMS`-d vectors. Documents are embedded as-is; queries carry the task instruction
    (Qwen3-Embedding is instruction-aware on the query side only).

    One text per model call: the int8 model quantizes activations with one scale per batch, so batching
    makes a text's vector depend on its neighbours (measured cosine ~0.95 vs alone).
    """

    def __init__(self, model_dir: Path, *, max_tokens: int = 128) -> None:
        """
        :param model_dir: Folder holding the files of :data:`MODEL_FILES` (flat, by file name).
        :param max_tokens: Longer texts are truncated to this many tokens.
        :raises NotInstalledError: If a model file is missing.
        """
        if not all((model_dir / Path(name).name).is_file() for name in MODEL_FILES):
            raise NotInstalledError(None, model_dir)
        self._session = ort.InferenceSession(str(model_dir / "model_int8.onnx"), providers=["CPUExecutionProvider"])
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))  # appends <|endoftext|>
        self._tokenizer.enable_truncation(max_tokens)
        self._past = [i for i in self._session.get_inputs() if i.name.startswith("past_key_values.")]

    def documents(self, texts: Sequence[str]) -> Floats:
        """
        Embed definitions as-is (no task instruction), one model call per text so each vector is
        independent of the others.

        :param texts: Texts to embed; each is truncated to ``max_tokens`` tokens.
        :returns: Unit-length vectors of shape ``(len(texts), MODEL_DIMS)``, row-aligned with ``texts``;
            shape ``(0, MODEL_DIMS)`` if ``texts`` is empty.
        """
        return np.stack([self._run(text) for text in texts]) if texts else np.empty((0, MODEL_DIMS), np.float32)

    def query(self, text: str) -> Floats:
        """
        Embed a search query, prefixed with the retrieval task instruction.

        :param text: Query text.
        :returns: Unit-length vector of shape ``(MODEL_DIMS,)``.
        """
        return self._run(f"Instruct: {QUERY_TASK}\nQuery:{text}")

    def _run(self, text: str) -> Floats:
        ids = np.array([self._tokenizer.encode(text).ids], np.int64)
        feeds = {
            "input_ids": ids,
            "attention_mask": np.ones_like(ids),
            "position_ids": np.arange(ids.shape[1], dtype=np.int64)[None, :],
            **{p.name: np.zeros((1, p.shape[1], 0, p.shape[3]), np.float32) for p in self._past},
        }
        last = np.asarray(self._session.run(["last_hidden_state"], feeds)[0][0, -1], np.float32)  # final <|endoftext|>
        return (last / np.linalg.norm(last)).astype(np.float32)
