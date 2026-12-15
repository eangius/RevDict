from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from revdict.embed import MODEL_GRAPH, MODEL_WEIGHTS, externalize


# Moving the weights out of the graph file leaves the model's outputs bit-for-bit unchanged.
def test__externalized_model_computes_the_same(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(256, 512)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "matmul",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 256])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 512])],
        [numpy_helper.from_array(weights, "w")],
    )
    inline = tmp_path / "inline.onnx"
    # stamped like the real model (opset 14, IR 7), so the oldest supported onnxruntime loads it
    onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=7), inline)

    (tmp_path / "out").mkdir()
    externalize(inline, tmp_path / "out")
    assert (tmp_path / "out" / MODEL_GRAPH).stat().st_size < 1024 < (tmp_path / "out" / MODEL_WEIGHTS).stat().st_size

    x = rng.normal(size=(3, 256)).astype(np.float32)
    before, after = (
        ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        for path in (inline, tmp_path / "out" / MODEL_GRAPH)
    )
    assert np.array_equal(before, after)
