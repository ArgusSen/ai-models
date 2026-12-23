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

## rf-detr-n-8bit – made by ArgusSen

Release **[v2](https://github.com/ArgusSen/ai-models/releases/tag/v2)** has `rf-detr-n-8bit.onnx` + `.yaml`: RF-DETR nano made smaller for small
machines. It is **modified**: made from `rf-detr-n.onnx` above with [`make-8bit.py`](make-8bit.py), which turns the matrix multiplications into
8-bit numbers (ONNX Runtime dynamic quantization). Same licence (Apache-2.0).

| | rf-detr-n | rf-detr-n-8bit |
|---|---|---|
| Size | 120 MB | 34 MB |
| CPU time per picture (one PC, two threads) | about 0.33 s | about 0.17 s |
| Memory in ArgusSen's AI program | about 220 MB | about 140 MB |
| People found in 400 camera pictures, at 50 % certainty* | 186 of 193 | 184 of 193 |

\* Measured against what two larger models agreed on (rf-detr-m and rt-detrv2-m), not against pictures checked by hand.
