"""
ABOUT: Text sentence embedding with int8 ONNX. Shared by pack building & queries so both
sides produce comparable vectors.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from revdict.errors import NotInstalledError
from revdict.pack import Floats

MODEL_REPO = "onnx-community/Qwen3-Embedding-0.6B-ONNX"
MODEL_REVISION = "c25a394dd583836952667c12f008335071b3f43d"
MODEL_FILES = {  # upstream repo path -> sha256; downloaded, then converted to INSTALLED_FILES by externalize()
    "onnx/model_int8.onnx": "6d0ea863f78b4a84afa3c7fcba1ec341572b5e28121aef77b7092b1dfdf679c7",
    "tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
}
# Installed model folder. The weights live beside the graph as ONNX external data, which ONNX Runtime
# memory-maps; inside the graph file they would be parsed and copied (measured: +932 MB loaded vs +468 MB).
MODEL_GRAPH = "model.onnx"
MODEL_WEIGHTS = "model.onnx.data"  # file name recorded inside MODEL_GRAPH
MODEL_TOKENIZER = "tokenizer.json"
INSTALLED_FILES = (MODEL_GRAPH, MODEL_WEIGHTS, MODEL_TOKENIZER)
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{{file}}"  # .format(file=repo path)
MODEL_ID = f"{MODEL_REPO}@{MODEL_REVISION[:12]}/model_int8"
MODEL_SLUG = MODEL_ID.replace("/", "_")  # MODEL_ID as one folder name
MODEL_DIMS = 1024  # width of the model's output vectors, before any pack reduction
QUERY_TASK = "Given a description of a concept, retrieve the dictionary definitions of the word it describes"


def externalize(graph: Path, folder: Path) -> None:
    """
    Re-save a downloaded ONNX model in the installed layout: weights moved to :data:`MODEL_WEIGHTS`, computation
    unchanged (outputs bit-identical). One-off, when the model is installed: it loads the inline model, so memory
    peaks at about twice the model size (~1.4 GB for Qwen3).

    :param graph: ONNX file with its weights inline, as published upstream.
    :param folder: Existing folder; receives :data:`MODEL_GRAPH` and :data:`MODEL_WEIGHTS`.
    """
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # serialise the graph as-is
    options.optimized_model_filepath = str(folder / MODEL_GRAPH)
    options.add_session_config_entry("session.optimized_model_external_initializers_file_name", MODEL_WEIGHTS)
    options.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
    ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])


class Embedder:
    """
    Unit-length :data:`MODEL_DIMS`-d vectors. Documents are embedded as-is; queries carry the task instruction
    (Qwen3-Embedding is instruction-aware on the query side only).

    One text per model call: the int8 model quantizes activations with one scale per batch, so batching
    makes a text's vector depend on its neighbours (measured cosine ~0.95 vs alone).
    """

    def __init__(self, model_dir: Path, *, max_tokens: int = 128, low_memory: bool = True) -> None:
        """
        :param model_dir: Folder holding the files of :data:`INSTALLED_FILES`.
        :param max_tokens: Longer texts are truncated to this many tokens.
        :param low_memory: Keep the weights memory-mapped instead of pre-packing a faster private copy; costs are
            measured on :class:`revdict.Engine`. Vectors are bit-identical either way.
        :raises NotInstalledError: If a model file is missing.
        """
        if not all((model_dir / name).is_file() for name in INSTALLED_FILES):
            raise NotInstalledError(None, model_dir)
        options = ort.SessionOptions()
        if low_memory:
            options.add_session_config_entry("session.disable_prepacking", "1")
        self._session = ort.InferenceSession(
            str(model_dir / MODEL_GRAPH), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = _tokenizer(model_dir / MODEL_TOKENIZER, max_tokens)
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


def _tokenizer(path: Path, max_tokens: int) -> Any:
    """
    :returns: The model's tokenizer, truncating to ``max_tokens`` and appending ``<|endoftext|>``, with an
        ``encode(text).ids`` method. tokenizers 1.0 changed the API but not the ids (checked on the model's tokenizer).
    """
    tokenizer: Any = Tokenizer.from_file(str(path))  # Any: its API depends on the installed version
    if not hasattr(tokenizer, "compile"):  # tokenizers < 1.0
        tokenizer.enable_truncation(max_tokens)
        return tokenizer
    from tokenizers import Truncation  # type: ignore[attr-defined, unused-ignore]

    tokenizer.truncation = Truncation(max_length=max_tokens)
    return tokenizer.compile()
