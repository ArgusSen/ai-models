# ArgusSen AI models (mirror)

Copies of the AI models that [ArgusSen](https://github.com/ArgusSen/argussen) can use for its built-in AI
(object detection with [Blue Onyx](https://github.com/xnorpx/blue-onyx)), so ArgusSen keeps working if an upstream
download ever disappears. ArgusSen downloads from the original place first and only uses this mirror as a fallback –
with the same SHA-256 checksums, so the files are byte for byte the originals.

The files are in the release **[v1](https://github.com/ArgusSen/ai-models/releases/tag/v1)** (single files are too
large for a Git repository). `SHA256SUMS` lists their checksums.

| File | Model | Original (ONNX version) | Licence |
|---|---|---|---|
| `rf-detr-n/s/m.onnx` + `.yaml` | RF-DETR nano / small / medium (Roboflow) | [huggingface.co/xnorpx/rf-detr](https://huggingface.co/xnorpx/rf-detr) at revision `5deb550b9ebc2d24c0a1872a2af50692936eef4e` | Apache-2.0 |
| `rt-detrv2-s/m.onnx` + `.yaml` | RT-DETRv2 small / medium ([lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR)) | [huggingface.co/xnorpx/rt-detr2-onnx](https://huggingface.co/xnorpx/rt-detr2-onnx) at revision `c7d9ed2f629cc8279ea0f6b84e1a86f7b82f0795` | Apache-2.0 |

The models are unchanged and are distributed under the Apache License 2.0 (see `LICENSE`). RF-DETR is by Roboflow
([github.com/roboflow/rf-detr](https://github.com/roboflow/rf-detr)); RT-DETRv2 by Wenyu Lv et al.
([github.com/lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR)); the ONNX versions are by the author of Blue Onyx.
All trademarks belong to their owners.
