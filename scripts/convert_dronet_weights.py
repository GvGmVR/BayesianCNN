#!/usr/bin/env python3
"""Converts the published DroNet weights (Keras, float) to the 8-bit format of
the accelerator.

    python scripts/convert_dronet_weights.py model_weights.h5 calib.npz board/dronet_real.npz

calib.npz holds "images": (K, 200, 200) uint8, grayscale, resized to 320x240 and
cropped to the 200x200 at the bottom centre, as DroNet does it.

Needs numpy and h5py. How the float network maps to the hardware:

  * Batch norm + ReLU:  relu(G * (x + T)), G > 0. T is added to the bias of the
    layer that makes x, so the ReLU threshold is at 0. G goes into the weights of
    the layer that reads x. The 1x1 shortcut reads x + T too; the constant this
    adds is taken out again through its own bias.
  * Every channel has its own step size; the next layer's weights absorb it.
  * The requantizer rounds down and its bias is a whole number of output steps.
    The step size is therefore stretched slightly, until bias + 1/2 is whole.
  * DroNet pools 3x3 stride 2, the hardware only 2x2. Conv 1 therefore runs
    without pooling (pool = 0) and the ARM pools between conv 1 and block 1.
  * The pixel is split over two input channels, (p+1)>>1 and p>>1, so all
    8 bits are kept although the hardware input is signed.
"""
import sys

import h5py
import numpy as np

import dronet_golden as dg

PC = PF = 16
STRIP_ROWS = 10
EPS = 1e-3              # Keras batch norm epsilon in model_struct.json
COLL_LOGIT_MAX = 16.0   # sigmoid is 0 or 1 to 7 digits beyond this
STEER_MAX = 1.5         # the training labels are within -1..1
IMAGE_LUT = np.stack([np.minimum((np.arange(256) + 1) >> 1, 127), np.arange(256) >> 1]).astype(np.int8)


# ------------------------------------------------------------------ float model
def load_float(path):
    """Kernels as (out, in, kh, kw), batch norm as (G, T)."""
    with h5py.File(path, "r") as f:
        get = lambda layer, name: f[layer][layer][name + ":0"][()].astype(np.float64)
        conv = {}
        for n in range(1, 11):
            conv[n] = (get("conv2d_%d" % n, "kernel").transpose(3, 2, 0, 1), get("conv2d_%d" % n, "bias"))
        bn = {}
        for n in range(1, 7):
            g, b, m, v = (get("batch_normalization_%d" % n, k)
                          for k in ("gamma", "beta", "moving_mean", "moving_variance"))
            G = g / np.sqrt(v + EPS)
            assert (G > 0).all(), "a negative batch norm scale cannot be folded"
            bn[n] = (G, b / G - m)
        w = np.stack([get("dense_1", "kernel")[:, 0], get("dense_2", "kernel")[:, 0]])  # steering, collision
        fc = (w.reshape(2, 7, 7, 128).transpose(0, 3, 1, 2),
              np.array([get("dense_1", "bias")[0], get("dense_2", "bias")[0]]))
    return conv, bn, fc


def conv2d(x, w, stride, pad):
    """x (N, C, H, W), w (F, C, k, k), pad (before, after). Exact for the
    integer model: every sum stays far below 2^53."""
    n, c, h, wd = x.shape
    k = w.shape[2]
    x = np.pad(x, ((0, 0), (0, 0), pad, pad)).astype(np.float64)
    ho, wo = (h + sum(pad) - k) // stride + 1, (wd + sum(pad) - k) // stride + 1
    out = np.zeros((n, w.shape[0], ho, wo))
    for i in range(k):
        for j in range(k):
            p = x[:, :, i:i + (ho - 1) * stride + 1:stride, j:j + (wo - 1) * stride + 1:stride]
            out += np.tensordot(p, w[:, :, i, j].astype(np.float64), axes=([1], [1])).transpose(0, 3, 1, 2)
    return out


def pool3(x):
    """3x3 stride-2 max pool without padding, (..., 100, 100) -> (..., 49, 49)."""
    n = (x.shape[-1] - 3) // 2 + 1
    r = np.maximum(np.maximum(x[..., 0:2 * n:2, :], x[..., 1:2 * n:2, :]), x[..., 2:2 * n + 1:2, :])
    return np.maximum(np.maximum(r[..., 0:2 * n:2], r[..., 1:2 * n:2]), r[..., 2:2 * n + 1:2])


# ----------------------------------------------------------------- quantization
def ch(v):
    return np.asarray(v)[None, :, None, None]


def bounds(x):
    a = np.moveaxis(x, 1, 0).reshape(x.shape[1], -1)
    return a.min(1), a.max(1)


def fit_step(step, offset, floors):
    """Smallest step >= step for which offset/step + floors/2 is a whole number."""
    h = floors / 2.0
    n = offset / step + h
    whole = np.where(offset >= 0, np.floor(n), np.ceil(n))
    ok = np.abs(whole - h) > 8           # else the stretch would cost too much range
    new = np.where(ok, offset / np.where(ok, whole - h, 1), step)
    return new, np.rint(offset / new + h).astype(np.int64)


class Layer:
    """One convolution: int8 weights, 16-bit scale per filter, integer bias, shift."""

    def __init__(self, w_eff, step_out, bias):
        peak = np.abs(w_eff).reshape(len(w_eff), -1).max(1)
        sw = np.where(peak > 0, peak, 1) / 127.0
        self.w = np.rint(w_eff / sw[:, None, None, None]).astype(np.int64)
        m = np.where(peak > 0, sw / step_out, 0)
        self.shift = int(min(30, np.floor(np.log2(32767 / m.max()))))
        self.scale = np.maximum(np.rint(m * 2.0 ** self.shift), 1).astype(np.int64)
        self.bias = np.asarray(bias, dtype=np.int64)

    def acc(self, x, stride, pad):
        return np.rint(conv2d(x, self.w, stride, pad)).astype(np.int64)

    def requant(self, acc):
        return dg.sat8((acc * ch(self.scale) >> self.shift) + ch(self.bias))

    def __call__(self, x, stride, pad):
        return self.requant(self.acc(x, stride, pad))


def lanes(images):
    return np.stack([IMAGE_LUT[0][images], IMAGE_LUT[1][images]], axis=1).astype(np.int64)


def correct(layer, got, want, step):
    """Moves the bias by the mean error, in whole steps."""
    d = np.rint((want - got).mean(axis=(0, 2, 3)) / step).astype(np.int64)
    layer.bias += d


def quantize(conv, bn, fc, images):
    """Returns the ten quantized convolutions in hardware order and out_scale."""
    qx = lanes(images)
    layers = []
    # conv 1
    w, b = conv[1]
    x = conv2d(images[:, None] / 255.0, w, 2, (1, 2)) + ch(b)
    G, T = bn[1]
    lo, hi = bounds(pool3(x))
    T = np.maximum(T, -hi)      # channel never active in the ReLU branch: keep its range small
    step = np.maximum(np.maximum(hi + T, -(lo + T)), 1e-6) / 127.0
    step, bias = fit_step(step, T + b, 1)
    L = Layer(np.repeat(w / 255.0, 2, axis=1), step, bias)
    layers.append(L)
    x, qx = pool3(x), pool3(L(qx, 2, (1, 2)))
    nc = 2
    for block in range(3):
        (wa, ba), (wb, bb), (ws, bs) = conv[nc], conv[nc + 1], conv[nc + 2]
        Ga, Ta = bn[2 * block + 2]
        # layer A: relu(BN(x)) -> 3x3 stride 2 -> BN -> relu
        ya = conv2d(np.maximum(G[:, None, None] * (x + ch(T)), 0), wa, 2, (1, 1)) + ch(ba)
        hi = np.maximum(bounds(ya)[1] + Ta, 1e-3)
        step_a, bias_a = fit_step(hi / 127.0, Ta + ba, 1)
        A = Layer(wa * (G * step)[None, :, None, None], step_a, bias_a)
        qa = np.maximum(A(np.maximum(qx, 0), 2, (1, 1)), 0)
        ra = np.maximum(ya + ch(Ta), 0)
        correct(A, qa * ch(step_a), ra, step_a)
        qa = np.maximum(A(np.maximum(qx, 0), 2, (1, 1)), 0)
        # layer B: 3x3 stride 1, plus the 1x1 stride-2 shortcut S
        yb = conv2d(Ga[:, None, None] * ra, wb, 1, (1, 1))
        ys = conv2d(x, ws, 2, (0, 0))
        total = yb + ys + ch(bb + bs)
        lo, hi = bounds(total)
        if block < 2:
            Gn, Tn = bn[2 * block + 3]
            Tn = np.maximum(Tn, -hi)
        else:
            Gn, Tn = np.ones(128), np.zeros(128)   # plain ReLU before the last layer
        # the shortcut is centred on its own range, layer B takes the rest of the bias
        slo, shi = bounds(ys)
        cs = -(slo + shi) / 2
        off = bb + bs + Tn
        blo, bhi = bounds(yb)
        neg = lo + Tn
        if block == 2:
            neg = np.zeros(128)                    # negative values are never used here
        peak = np.max([hi + Tn, -neg, (shi - slo) / 2, bhi + off - cs, -(blo + off - cs)], axis=0)
        step_n, bias_n = fit_step(np.maximum(peak, 1e-3) / 127.0, off, 2)
        const = np.einsum("fc,c->f", ws[:, :, 0, 0], T)          # S reads x + T
        bias_s = np.rint((cs - const) / step_n).astype(np.int64)
        bias_b = np.rint((off - const) / step_n + 1).astype(np.int64) - bias_s
        S = Layer(ws * step[None, :, None, None], step_n, bias_s)
        B = Layer(wb * (Ga * step_a)[None, :, None, None], step_n, bias_b)
        add = lambda: dg.sat8(B(qa, 1, (1, 1)) + S(qx, 2, (0, 0)))
        want = total + ch(Tn)
        correct(B, add() * ch(step_n), want, step_n)
        qx, x, G, T, step = add(), total, Gn, Tn, step_n
        layers += [S, A, B]
        nc += 3
    w, b = fc
    out_scale = np.array([STEER_MAX, COLL_LOGIT_MAX]) / 127.0
    out_scale, bias = fit_step(out_scale, b, 1)
    layers.append(Layer(w * step[None, :, None, None], out_scale, bias))
    return layers, out_scale


def run_int(layers, images):
    """Integer model without dropout; returns the unsaturated outputs too."""
    x = pool3(layers[0](lanes(images), 2, (1, 2)))
    for i in (1, 4, 7):
        S, A, B = layers[i:i + 3]
        a = np.maximum(A(np.maximum(x, 0), 2, (1, 1)), 0)
        x = dg.sat8(B(a, 1, (1, 1)) + S(x, 2, (0, 0)))
    return x, layers[10](np.maximum(x, 0), 1, (0, 0))[:, :, 0, 0]


# ------------------------------------------------------------- hardware network
class RealGolden(dg.Golden):
    """The bit-exact golden model with real weights and the ARM's 3x3 pooling."""

    def __init__(self, layers):
        # 196 gives the 49x49 map after conv 1 that DroNet has
        convs, hw = dg.build_dronet(196, 196, PC, PF, None)
        convs[0]["cin"] = 2
        strips = []
        for r in range(0, 100, STRIP_ROWS):
            top, bot = 2 * r - 1, 2 * (r + STRIP_ROWS - 1) + 3
            in0, in1 = max(0, top), min(199, bot)
            s = dict(hw[0])
            s.update(H_in=in1 - in0 + 1, W_in=200, H_out=STRIP_ROWS, W_out=100, pad_t=in0 - top,
                     pad_b=bot - in1, pad_l=1, pad_r=2, pool=dg.POOL_BYPASS, prefetch=int(r > 0),
                     src=("img", in0, in1 + 1), name="conv1 rows %d..%d" % (r, r + STRIP_ROWS - 1))
            strips.append(s)
        n = len(strips)
        for L in hw[1:]:
            if L["src"]:
                L["src"] = ("cat", list(range(n))) if L["src"][1] == 0 else ("out", L["src"][1] + n - 1)
        hw = strips + hw[1:]
        super().__init__(convs, hw, PC, PF, np.random.default_rng(0))
        for i, q in enumerate(layers):
            f, c = q.w.shape[:2]
            self.W[i][:] = 0
            self.W[i][:f, :c] = q.w
            self.scale[i][:], self.bias[i][:] = 1, 0
            self.scale[i][:f], self.bias[i][:f] = q.scale, q.bias
            self.shift_set[i] = q.shift
            for L in hw:
                if L["conv"] == i:
                    L["shift"] = q.shift
        self.strip_row0 = np.array([s["src"][1] for s in strips], dtype=np.int32)

    def fetch(self, src, outs, image):
        x = super().fetch(src, outs, image)
        return pool3(x) if src[0] == "cat" else x


def hw_image(image):
    x = np.zeros((PC, 200, 200), dtype=np.int64)
    x[:2] = lanes(image[None])[0]
    return x


def words(value, n):
    return [(value >> (32 * k)) & 0xFFFFFFFF for k in range(n)]


def main():
    h5, calib, dst = sys.argv[1:4]
    c = np.load(calib)
    conv, bn, fc = load_float(h5)
    layers, out_scale = quantize(conv, bn, fc, c["images"])
    g = RealGolden(layers)
    S, B, seed = 16, 1, 0x1D2C3B4A59687706F5E4D3C2B1A09788
    test = c["board_images"]
    res = [g.run(hw_image(im), len(g.hw), B, S, seed)[3][-1] for im in test]
    q = g.qparam_image()
    np.savez_compressed(
        dst, name="DroNet, published weights, 200x200", N=len(g.hw), B=B, S=S,
        seed=np.array(words(seed, 4), dtype=np.uint32),
        desc=np.array([words(dg.pack_desc(L), 5) for L in g.hw], dtype=np.uint32),
        scale=np.array([s for s, _ in q], dtype=np.uint16),
        bias=np.array([b for _, b in q], dtype=np.int32).view(np.uint32),
        weights=np.array(g.weight_image()).astype(np.int8).view(np.uint8),
        image_lut=IMAGE_LUT, strip_row0=g.strip_row0, host_pool=3, out_scale=out_scale.astype(np.float32),
        images=test, golden_mean=np.array([m for m, _ in res]).astype(np.int8),
        golden_var=np.array([v for _, v in res]).astype(np.uint16),
        **{k: c[k] for k in c.files if k.startswith("float_") or k == "labels"})
    print("weight words %d of 2048, scales %d of 1024, written to %s" % (g.n_wwords, g.n_qp, dst))


if __name__ == "__main__":
    main()
