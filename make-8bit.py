"""Makes the small 8-bit model from rf-detr-n.onnx (pip: onnxruntime onnx sympy): make-8bit.py <in.onnx> <out.onnx>

Only the matrix multiplications become 8-bit; 8-bit convolutions made other models slower. reduce_range (7 bits) keeps
the numbers right on older PCs without VNNI, per_channel keeps the accuracy.
"""
import sys

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

src, dst = sys.argv[1:]
quantize_dynamic(src, dst, op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8,
                 per_channel=True, reduce_range=True)
m = onnx.load(dst)
for n in m.graph.node:  # 12 MB of notes from the export
    n.ClearField("metadata_props")
    n.ClearField("doc_string")
m.graph.ClearField("value_info")
onnx.save(m, dst)
