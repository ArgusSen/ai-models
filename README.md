# ArgusSen AI models

Copies of the AI models that [ArgusSen](https://github.com/ArgusSen/argussen) can use for its built-in AI
(object detection), so ArgusSen keeps working if an upstream download ever disappears. ArgusSen 1.3.0 and newer download their model from here
(release v3 below). Older versions download from the original place first and only use this mirror (release v1) as a fallback.
Every download is checked with SHA-256.

The files in v1 are byte for byte the originals. They are in the release **[v1](https://github.com/ArgusSen/ai-models/releases/tag/v1)** (single files are too
large for a Git repository). `SHA256SUMS` lists their checksums.

| File | Model | Original (ONNX version) | Licence |
|---|---|---|---|
| `rf-detr-n/s/m.onnx` + `.yaml` | RF-DETR nano / small / medium (Roboflow) | [huggingface.co/xnorpx/rf-detr](https://huggingface.co/xnorpx/rf-detr) at revision `5deb550b9ebc2d24c0a1872a2af50692936eef4e` | Apache-2.0 |
| `rt-detrv2-s/m.onnx` + `.yaml` | RT-DETRv2 small / medium ([lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR)) | [huggingface.co/xnorpx/rt-detr2-onnx](https://huggingface.co/xnorpx/rt-detr2-onnx) at revision `c7d9ed2f629cc8279ea0f6b84e1a86f7b82f0795` | Apache-2.0 |

The models in v1 are unchanged and are distributed under the Apache License 2.0 (see `LICENSE`). RF-DETR is by Roboflow
([github.com/roboflow/rf-detr](https://github.com/roboflow/rf-detr)); RT-DETRv2 by Wenyu Lv et al.
([github.com/lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR)); the ONNX versions are by the author of Blue Onyx.
All trademarks belong to their owners.

## v3: rf-detr-n, rebuilt by ArgusSen

Release **[v3](https://github.com/ArgusSen/ai-models/releases/tag/v3)** has the `rf-detr-n.onnx` + `.yaml` that ArgusSen uses from version 1.3.0. It is **modified**: made from
`rf-detr-n.onnx` in v1 with [`make-model.py`](make-model.py). The weights are the original's (nothing is trained), in 8-bit numbers and in a new graph.
Same licence (Apache-2.0).

**It only opens in ArgusSen's own AI program** (`argussen-ai`), because it uses two operations made for it (`argussen.VitLayer` and
`argussen.MatMul8`). For anything else, use the file in v1.

| | v1 | v3 |
|---|---|---|
| Size | 120 MB | 29 MB |
| CPU time per picture (one PC with AVX-VNNI, two threads) | 0.32 s | 0.11 s |
| Memory in ArgusSen's AI program | 230 MB | 100 MB |
| People found in 428 camera pictures, at 50 % certainty* | 217 of 226 | 216 of 226 |

\* Measured against what two larger models agreed on (rf-detr-m and rt-detrv2-m), not against pictures checked by hand.

## gpu-v1: the AI on an Intel graphics chip

Release **[gpu-v1](https://github.com/ArgusSen/ai-models/releases/tag/gpu-v1)** has what ArgusSen 1.3.0 downloads when *AI on the graphics chip* is switched on.
Nothing in it is needed otherwise.

| File | For | SHA-256 |
|---|---|---|
| `argussen-gpu-gen12.tar.gz` (228 MB) | Intel graphics, 11th generation and newer | `e96378da8a823b69478a45d5d462c3b2d94205b87130195b0460c4c5134d4654` |
| `argussen-gpu-legacy.tar.gz` (166 MB) | Intel graphics, 5th to 10th generation | `a0b79fa62708f9ea3bbf22ab8c793b6fd084b084e5277afb4f3cb3601365aa32` |

Each contains unchanged libraries from [OpenVINO](https://github.com/openvinotoolkit/openvino) (Apache-2.0), Intel's
[compute runtime](https://github.com/intel/compute-runtime) and [graphics compiler](https://github.com/intel/intel-graphics-compiler) (MIT and others) and the
OpenCL loader (BSD-2-Clause), with their licence texts in the folder `licenses`, plus `rf-detr-n` from v1 converted to 16-bit numbers (Apache-2.0).
