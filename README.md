# ArgusSen AI models

Copies of the AI models that [ArgusSen](https://github.com/ArgusSen/argussen) can use for its built-in AI
(object detection), so ArgusSen keeps working if an upstream download ever disappears. ArgusSen downloads from the original place first and only uses this mirror as a fallback –
with the same SHA-256 checksums, so the files are byte for byte the originals.

The files are in the release **[v1](https://github.com/ArgusSen/ai-models/releases/tag/v1)** (single files are too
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
