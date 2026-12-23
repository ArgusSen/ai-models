"""Rebuilds rf-detr-n.onnx as a graph with less work for ONNX Runtime on a CPU (pip: onnxruntime onnx onnxsim pillow).

make-model.py <rf-detr-n.onnx> <out.onnx> [--size 384] [--queries 300] [--float]

The weights are the model's own; nothing is trained. Everything is laid out as tokens × channels, the layer scales are
part of the matrices, and the parts that do not depend on the picture are gone.
"""
import argparse
import itertools

import numpy as np
import onnx
import onnxsim
from onnx import helper, numpy_helper
from PIL import Image

MS = "com.microsoft"


class Graph:
    """Collects nodes; every method returns the name(s) of the node's output(s)."""

    def __init__(self):
        self.nodes, self.inits, self.count, self.seen = [], [], itertools.count(), {}

    def const(self, v):
        v = np.asarray(v)
        key = (v.dtype.str, v.shape, v.tobytes())
        if key not in self.seen:
            self.seen[key] = f"c{next(self.count)}"
            self.inits.append(numpy_helper.from_array(np.ascontiguousarray(v) if v.ndim else v, self.seen[key]))
        return self.seen[key]

    def op(self, kind, *x, outs=1, out=None, domain="", **attrs):
        x = [v if isinstance(v, str) else self.const(v) for v in x]
        names = [out] if out else [f"{kind}{next(self.count)}" for _ in range(outs)]
        self.nodes.append(helper.make_node(kind, x, names, domain=domain, name=names[0], **attrs))
        return names[0] if outs == 1 else names

    def reshape(self, x, *shape):
        return self.op("Reshape", x, np.array(shape, np.int64))

    def transpose(self, x, *perm):
        return self.op("Transpose", x, perm=perm)

    def slice(self, x, start, end, axis):
        return self.op("Slice", x, *(np.array([v], np.int64) for v in (start, end, axis)))


def pick_weights(src, size):
    """The model's weights in the order they are used, via a simplified copy of the graph."""
    m, ok = onnxsim.simplify(onnx.load(src), overwrite_input_shapes={"input": [1, 3, 384, 384]})
    assert ok
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    use = ("Conv", "MatMul", "Gemm", "LayerNormalization", "Add", "Mul", "Concat")
    out = []
    for n in m.graph.node:
        if n.op_type in use:
            for x in n.input:
                if x in init:
                    w = init[x]
                    trans = n.op_type == "Gemm" and any(a.name == "transB" and a.i for a in n.attribute)
                    out.append(w.T if trans and w.ndim == 2 else w)
    return iter(out)


def build(src, size=384, queries=300, quant=True, own=True):
    g = Graph()
    weights = pick_weights(src, size)

    def take(*shape):
        w = next(weights)
        assert w.shape == shape, (w.shape, shape)
        return w

    def matrix(w, b):
        """What the program's own operations want: 8-bit weights stored as 16 outputs × 4 inputs, their scale, the
        offset and the sums."""
        n, m = w.shape
        w = np.pad(w, ((0, 0), (0, -m % 16)))
        s = np.maximum(np.abs(w).max(0) / 127, 1e-12).astype(np.float32)
        q = np.round(w / s).astype(np.int8)
        return q.reshape(n // 4, 4, -1, 16).transpose(2, 0, 3, 1), s, b, q.sum(0, dtype=np.int32)

    def fc(x, w, b, side=0):
        """x·w + b"""
        if own:
            return g.op("MatMul8", x, *matrix(w, b), side=side, domain="argussen")
        if not quant:
            return g.op("Gemm", x, w, b)
        # ±64 and not ±127: on PCs without VNNI, ONNX Runtime adds two products in 16 bits
        s = np.maximum(np.abs(w).max(0) / 64, 1e-12).astype(np.float32)
        q = np.round(w / s).astype(np.int8)
        return g.op("DynamicQuantizeMatMul", x, q, s, np.zeros(len(s), np.int8), b, domain=MS)

    def norm(x, n, eps, w=None):
        return g.op("LayerNormalization", x, *(w or (take(n), take(n))), axis=-1, epsilon=eps)

    P, D, WIN, HEADS = 16, 384, 2, 6
    S = size // P                      # patches along a side
    N, half = S * S, S // WIN
    B, T = WIN * WIN, half * half + 1  # windows, tokens in each

    # ---- pictures to tokens: a matrix over each patch instead of a convolution
    w, b = take(D, 3, P, P), take(D)
    x = g.reshape("input", 3, S, P, S, P)
    x = g.reshape(g.transpose(x, 1, 3, 0, 2, 4), N, 3 * P * P)
    x = fc(x, w.reshape(D, -1).T, b)
    cls, pos = take(1, 1, D), take(1, 577, D)[0]
    grid = pos[1:].reshape(24, 24, D)
    if S != 24:  # as the model's own code does it for other sizes
        grid = np.stack([np.asarray(Image.fromarray(grid[..., i]).resize((S, S), Image.BICUBIC)) for i in range(D)], -1)
    x = g.op("Add", x, grid.reshape(N, D).astype(np.float32))
    x = g.reshape(g.transpose(g.reshape(x, WIN, half, WIN, half, D), 0, 2, 1, 3, 4), B, T - 1, D)
    x = g.op("Concat", np.repeat(cls + pos[0], B, 0).astype(np.float32), x, axis=1)
    x = g.reshape(x, B * T, D)

    # ---- the backbone
    features = []
    for layer in range(12):
        if own:
            n1 = take(D), take(D)
            wqkv, bqkv = take(D, 3 * D), np.concatenate([take(D), take(D), take(D)])
            wo, bo, so = take(D, D), take(D), take(D)
            n2 = take(D), take(D)
            w1, b1, w2, b2, s2 = take(D, 4 * D), take(4 * D), take(4 * D, D), take(D), take(D)
            x = g.op("VitLayer", x, *n1, *matrix(wqkv, bqkv), *matrix(wo * so, bo * so), *n2, *matrix(w1, b1),
                     *matrix(w2 * s2, b2 * s2), windows=1 if layer in (3, 6, 9) else B, domain="argussen")
            if layer % 3 == 2:
                features.append(x)
            continue
        bb, tt = (1, B * T) if layer in (3, 6, 9) else (B, T)
        h = norm(x, D, 1e-6)
        wqkv = take(D, 3 * D)
        bqkv = np.concatenate([take(D), take(D), take(D)])
        wo, bo, so = take(D, D), take(D), take(D)
        h = g.reshape(fc(h, wqkv, bqkv), bb, tt, 3, HEADS, D // HEADS)
        q, k, v = (g.reshape(p, bb, HEADS, tt, -1) for p in
                   g.op("Split", g.transpose(h, 2, 0, 3, 1, 4), axis=0, outs=3))
        a = g.op("FusedMatMul", q, k, transB=1, alpha=(D // HEADS) ** -0.5, domain=MS)
        h = g.op("MatMul", g.op("Softmax", a, axis=-1), v)
        h = g.reshape(g.transpose(h, 0, 2, 1, 3), B * T, D)
        x = g.op("Add", x, fc(h, wo * so, bo * so))
        h = norm(x, D, 1e-6)
        h = g.op(GELU, fc(h, take(D, 4 * D), take(4 * D)), domain=MS)
        w2, b2, s2 = take(4 * D, D), take(D), take(D)
        x = g.op("Add", x, fc(h, w2 * s2, b2 * s2))
        if layer % 3 == 2:
            features.append(x)

    # ---- the projector
    h = g.reshape(g.op("Concat", *features, axis=1), B * T, 4, D)
    last = take(D), take(D)
    for _ in range(3):  # the same for all four
        assert (take(D) == last[0]).all() and (take(D) == last[1]).all()
    h = norm(h, D, 1e-6, last)
    h = g.slice(g.reshape(h, B, T, 4 * D), 1, T, 1)
    h = g.reshape(g.transpose(g.reshape(h, WIN, WIN, half, half, 4 * D), 0, 2, 1, 3, 4), N, 4 * D)

    def act(y, n):
        y = g.op("LayerNormalization", y, take(n, 1, 1).ravel(), take(n, 1, 1).ravel(), axis=-1, epsilon=1e-6)
        return g.op("QuickGelu", y, alpha=1.0, domain=MS)

    def conv3(y, w, n):
        """3×3 convolution as a matrix over each point's 9 neighbours."""
        flat, none = w.transpose(3, 2, 1, 0).reshape(9 * n, n), np.zeros(n, np.float32)
        if own:
            return fc(y, flat, none, S)
        if not quant:
            y = g.reshape(g.transpose(y, 1, 0), 1, n, S, S)
            y = g.op("Conv", y, w, kernel_shape=[3, 3], pads=[1, 1, 1, 1])
            return g.transpose(g.reshape(y, n, N), 1, 0)
        y = g.op("Pad", g.reshape(y, S, S, n), np.array([1, 1, 0, 1, 1, 0], np.int64))
        for axis in (0, 1):
            y = g.op("Concat", *(g.slice(y, i, S + i, axis) for i in range(3)), axis=2)
        # now ordered by column, then row, then channel
        return fc(g.reshape(y, N, 9 * n), flat, none)

    h = act(fc(h, take(256, 1536, 1, 1)[..., 0, 0].T, np.zeros(256, np.float32)), 256)
    first, y = g.op("Split", h, axis=1, outs=2)
    keep = [first, y]
    for _ in range(3):
        for _ in range(2):
            y = act(conv3(y, take(128, 128, 3, 3), 128), 128)
        keep.append(y)
    h = act(fc(g.op("Concat", *keep, axis=1), take(256, 640, 1, 1)[..., 0, 0].T, np.zeros(256, np.float32)), 256)
    memory = g.op("LayerNormalization", h, take(256, 1, 1).ravel(), take(256, 1, 1).ravel(), axis=-1, epsilon=1e-6)

    # ---- where to look: the best places become the queries' starting boxes
    def mlp(y, *outs, n=256):
        for i, o in enumerate(outs):
            y = fc(y, take(n, o), take(o))
            y, n = (g.op("Relu", y) if i < len(outs) - 1 else y), o
        return y

    K = queries
    h = norm(fc(memory, take(256, 256), take(256)), 256, 1e-5)
    score = g.op("ReduceMax", fc(h, take(256, 91), take(91)), axes=[1], keepdims=0)
    best = g.op("TopK", score, np.array([K], np.int64), axis=0, outs=2)[1]
    delta = mlp(g.op("Gather", h, best, axis=0), 256, 256, 4)
    c = (np.arange(S, dtype=np.float32) + 0.5) / S
    centre = np.stack([np.tile(c, S), np.repeat(c, S)], 1)
    dxy, dwh = g.op("Split", delta, axis=1, outs=2)
    xy = g.op("Add", g.op("Mul", dxy, np.float32(0.05)), g.op("Gather", centre, best, axis=0))
    wh = g.op("Mul", g.op("Exp", dwh), np.float32(0.05))
    rxy, rwh = take(1, 300, 2)[0, :K], take(1, 300, 2)[0, :K]
    xy = g.op("Add", g.op("Mul", wh, rxy), xy)
    wh = g.op("Mul", wh, rwh)

    # ---- the decoder
    freq = (2 * np.pi / 10000 ** (2 * (np.arange(128) // 2) / 128)).astype(np.float32)[::2]
    # order: y, x, w, h; sine and cosine alternate
    box = g.op("Gather", g.op("Concat", xy, wh, axis=1), np.array([1, 0, 2, 3], np.int64), axis=1)
    ang = g.op("Mul", g.reshape(box, K, 4, 1), freq)
    emb = g.reshape(g.op("Concat", g.op("Unsqueeze", g.op("Sin", ang), np.array([3], np.int64)),
                         g.op("Unsqueeze", g.op("Cos", ang), np.array([3], np.int64)), axis=3), K, 512)
    place = mlp(emb, 256, 256, n=512)
    H = 8

    def heads(y):
        return g.transpose(g.reshape(y, K, H, 32), 1, 0, 2)

    tgt = take(1, 300, 256)[0, :K]
    for layer in range(2):
        qk = g.op("Add", tgt, place)
        q = heads(fc(qk, take(256, 256), take(256)))
        k = heads(fc(qk, take(256, 256), take(256)))
        if layer == 0:
            v = take(1, 8, 300, 32)[0, :, :K]
        else:
            v = heads(fc(tgt, take(256, 256), take(256)))
        a = g.op("Softmax", g.op("FusedMatMul", q, k, transB=1, alpha=32 ** -0.5, domain=MS), axis=-1)
        h = g.reshape(g.transpose(g.op("MatMul", a, v), 1, 0, 2), K, 256)
        h = fc(h, take(256, 256), take(256))
        if layer == 0:
            assert (take(1, 300, 256)[0, :K] == tgt).all()
        tgt = norm(g.op("Add", tgt, h), 256, 1e-5)
        qp = g.op("Add", tgt, place)
        val = fc(memory, take(256, 256), take(256))
        off = g.reshape(fc(qp, take(256, 64), take(64)), K, 16, 2, 2)
        aw = g.op("Softmax", g.reshape(fc(qp, take(256, 32), take(32)), K, 16, 2), axis=-1)
        # sampling points from -1 to 1: 2·(xy + off/2·wh/2) − 1
        pts = g.op("Add", g.op("Mul", off, g.op("Mul", g.reshape(wh, K, 1, 1, 2), np.float32(0.5))),
                   g.op("Sub", g.op("Mul", g.reshape(xy, K, 1, 1, 2), np.float32(2)), np.float32(1)))
        got = g.op("GridSample", g.reshape(g.transpose(val, 1, 0), 16, 16, S, S), g.transpose(pts, 1, 0, 2, 3),
                   mode="bilinear", padding_mode="zeros", align_corners=0)
        got = g.op("Mul", got, g.reshape(g.transpose(aw, 1, 0, 2), 16, 1, K, 2))
        got = g.op("ReduceSum", got, np.array([-1], np.int64), keepdims=0)
        h = fc(g.transpose(g.reshape(got, 256, K), 1, 0), take(256, 256), take(256))
        tgt = norm(g.op("Add", tgt, h), 256, 1e-5)
        h = fc(g.op("Relu", fc(tgt, take(256, 2048), take(2048))), take(2048, 256), take(256))
        tgt = norm(g.op("Add", tgt, h), 256, 1e-5)
    h = norm(tgt, 256, 1e-5)
    d = mlp(h, 256, 256, 4)
    dxy, dwh = g.op("Split", d, axis=1, outs=2)
    box = g.op("Concat", g.op("Add", g.op("Mul", dxy, wh), xy), g.op("Mul", g.op("Exp", dwh), wh), axis=1)
    g.op("Reshape", box, np.array([1, K, 4], np.int64), out="dets")
    g.op("Reshape", fc(h, take(256, 91), take(91)), np.array([1, K, 91], np.int64), out="labels")
    assert next(weights, None) is None

    info = helper.make_tensor_value_info
    F = onnx.TensorProto.FLOAT
    graph = helper.make_graph(g.nodes, "rf-detr-n", [info("input", F, [1, 3, size, size])],
                              [info("dets", F, [1, K, 4]), info("labels", F, [1, K, 91])], g.inits)
    return helper.make_model(graph, producer_name="argussen make-model.py", ir_version=10,
                             opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(MS, 1),
                                           helper.make_opsetid("argussen", 1)])


GELU = "FastGelu"

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--queries", type=int, default=300)
    p.add_argument("--float", action="store_true", help="not 8 bits")
    p.add_argument("--plain", action="store_true", help="only ONNX Runtime's own operations")
    a = p.parse_args()
    onnx.save(build(a.src, a.size, a.queries, not a.float, not a.float and not a.plain), a.dst)
