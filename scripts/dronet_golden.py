#!/usr/bin/env python3
"""Bit-exact golden model of the BCNN accelerator running a PULP-DroNet style
network, plus the generator of every hex file the system testbench needs.

Only numpy is required. Run from the repository root, for example:

    python scripts/dronet_golden.py --preset mini --out sim/dronet_mini
    python scripts/dronet_golden.py --preset full --out sim/dronet_full --strip-rows 10

What is modelled, exactly as the RTL does it
  * input map stored as (c_tile, h, w) beats of PC channels, zero channels
    beyond the real C
  * zero padding per side, stride, kernels 1x1..7x7, filter tiles of PF
  * ReLU on the input read path (relu_in), INT8 x INT8 products, 32-bit
    accumulation (window order does not matter for the sum)
  * per-filter scale / bias, per-layer shift; requantizer
        v = (acc*scale + (bias << sh)) >> sh   (arithmetic, floor)
    then saturation to [-128, 127]; sh = shift - N_LFSR on layers whose input
    was masked (D13), clamped at 0
  * ReLU after the requantizer (relu_out)
  * shortcut add with saturation (sc_add) from the SC buffer written by an
    earlier layer (sc_write)
  * 2x2 stride-2 max / average pooling (average = floor(sum/4))
  * filter-wise MC dropout with the real LFSR mask stream: 128-bit LFSR,
    taps from bcnn_pkg.vh, LFSR_WIDTH warm-up bits discarded after the seed
    load, SIPO order (first bit -> mask bit PF-1), one mask word per filter
    tile per sample (Step 4) or one word per layer (Step 3 RTL)
  * intermediate-layer cache of layer N-B (pre-mask), replay into layer
    N-B+1 for samples 2..S with fresh masks
  * output reducer: integer mean (truncating division of |sum|, sign
    restored) and variance (sum_sq // S - mean^2, low 16 bits)

Files written to --out (all $readmemh format)
  tb_cfg.vh      `defines for the testbench (sizes, counts, file names)
  desc.hex       layer descriptors, entry 0 unused
  weights.hex    weight memory image, word index = addr*PF + bank
  qparams.hex    {scale16, bias32} per entry
  dram_in.hex    every beat the host streams into the accelerator, in order
  egress.hex     every beat the accelerator must stream out, in order
  egress_tag.hex (sample << 8) | layer for every egress beat
  result.hex     for s = 1..S: mean vector line, variance vector line
  layers.txt     human readable summary of the layer list
"""
import argparse
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Constants mirrored from rtl/bcnn_pkg.vh
# ---------------------------------------------------------------------------
LFSR_WIDTH = 128
LFSR_TAPS = (127, 125, 100, 98)
DEFAULT_SEED = 0xACE1BEEFCAFE123456789ABCDEF01357
POOL_BYPASS, POOL_MAX, POOL_AVG = 0, 1, 2

DESC = {  # name: (lsb, width)
    "H_in": (0, 16), "W_in": (16, 16), "H_out": (32, 16), "W_out": (48, 16),
    "C_tiles": (64, 10), "F_tiles": (74, 10), "KH": (84, 4), "KW": (88, 4),
    "stride": (92, 3), "pad_t": (95, 3), "pad_b": (98, 3), "pad_l": (101, 3),
    "pad_r": (104, 3), "w_base": (107, 16), "b_base": (123, 16),
    "shift": (139, 5), "relu_in": (144, 1), "relu_out": (145, 1),
    "pool": (146, 2), "sc_write": (148, 1), "sc_add": (149, 1),
    "reuse": (150, 1), "egress": (151, 1), "prefetch": (152, 1),
}
DESC_WIDTH = 160


def pack_desc(d):
    v = 0
    for k, (lsb, w) in DESC.items():
        x = int(d.get(k, 0))
        assert 0 <= x < (1 << w), (k, x)
        v |= x << lsb
    return v


# ---------------------------------------------------------------------------
# Mask stream (Stage 2)
# ---------------------------------------------------------------------------
class MaskStream:
    """Bit-exact model of bernoulli_sampler after a seed load."""

    def __init__(self, seed, pf, n_lfsr=1):
        self.pf = pf
        self.states = []
        for i in range(n_lfsr):
            s = seed ^ i
            if s == 0:
                s = DEFAULT_SEED
            self.states.append(s)
        for _ in range(LFSR_WIDTH):  # warm-up (D14)
            self._shift()
        self.words_used = 0

    def _shift(self):
        out = []
        for i, s in enumerate(self.states):
            fb = 0
            for t in LFSR_TAPS:
                fb ^= (s >> t) & 1
            out.append((s >> (LFSR_WIDTH - 1)) & 1)
            self.states[i] = ((s << 1) | fb) & ((1 << LFSR_WIDTH) - 1)
        return int(all(out))

    def next_word(self):
        """Mask vector m[f] for f in 0..PF-1 (first bit of the word -> f = PF-1)."""
        bits = [self._shift() for _ in range(self.pf)]
        m = np.zeros(self.pf, dtype=np.int64)
        for k, b in enumerate(bits):
            m[self.pf - 1 - k] = b
        self.words_used += 1
        return m


# ---------------------------------------------------------------------------
# Arithmetic helpers
# ---------------------------------------------------------------------------
def sat8(v):
    return np.clip(v, -128, 127)


def requant(acc, scale, bias, sh):
    # acc: (F, H, W) int64; scale/bias: (F,)
    v = acc * scale[:, None, None] + (bias[:, None, None] << sh)
    v = v >> sh  # numpy >> on int64 is arithmetic (floor)
    return sat8(v)


def conv(x, w, L):
    """x: (C_pad, H_in, W_in) int64 (after relu_in), w: (F_pad, C_pad, KH, KW)."""
    kh, kw, s = L["KH"], L["KW"], L["stride"]
    pt, pl = L["pad_t"], L["pad_l"]
    ho, wo = L["H_out"], L["W_out"]
    c, h, wd = x.shape
    # zero padded copy large enough for every tap
    ph = max(0, (ho - 1) * s + kh - pt - h)
    pw = max(0, (wo - 1) * s + kw - pl - wd)
    xp = np.zeros((c, h + pt + ph, wd + pl + pw), dtype=np.int64)
    xp[:, pt:pt + h, pl:pl + wd] = x
    acc = np.zeros((w.shape[0], ho, wo), dtype=np.int64)
    for i in range(kh):
        for j in range(kw):
            patch = xp[:, i:i + (ho - 1) * s + 1:s, j:j + (wo - 1) * s + 1:s]  # (C, ho, wo)
            acc += np.einsum("fc,chw->fhw", w[:, :, i, j], patch)
    assert np.abs(acc).max(initial=0) < 2 ** 31
    return acc


def pool2x2(y, mode):
    if mode == POOL_BYPASS:
        return y
    f, h, w = y.shape
    assert h % 2 == 0 and w % 2 == 0, "pooling needs even H_out / W_out"
    a = y[:, 0::2, 0::2]
    b = y[:, 0::2, 1::2]
    c = y[:, 1::2, 0::2]
    d = y[:, 1::2, 1::2]
    if mode == POOL_MAX:
        return np.maximum(np.maximum(a, b), np.maximum(c, d))
    return (a + b + c + d) >> 2


def to_beats(t, p):
    """(Cpad, H, W) -> list of beats (c_tile, h, w order), each a length-p vector."""
    c, h, w = t.shape
    assert c % p == 0
    beats = []
    for ct in range(c // p):
        blk = t[ct * p:(ct + 1) * p]
        for i in range(h):
            for j in range(w):
                beats.append(blk[:, i, j].copy())
    return beats


def beat_hex(v, width_bits=8):
    """Lane 0 in the least significant bits."""
    x = 0
    mask = (1 << width_bits) - 1
    for k, e in enumerate(v):
        x |= (int(e) & mask) << (k * width_bits)
    n = (len(v) * width_bits + 3) // 4
    return "%0*x" % (n, x)


# ---------------------------------------------------------------------------
# Network description
# ---------------------------------------------------------------------------
def out_dim(n, k, s, p0, p1):
    return (n + p0 + p1 - k) // s + 1


def build_dronet(H, W, pc, pf, rng, strip_rows=0, fc_out=2):
    """Returns (logical convs, hw layer list). Every hw layer dict carries the
    descriptor fields plus 'conv' (index of its weights) and 'src' (where its
    DRAM input comes from)."""
    convs = []  # dict(cin, cout, k)

    def new_conv(cin, cout, k):
        convs.append(dict(cin=cin, cout=cout, k=k))
        return len(convs) - 1

    tiles = lambda n, p: (n + p - 1) // p
    hw = []

    # Layer 1: 5x5 s2 pad2, fused 2x2 max pool, C=1 -> 32
    c1 = new_conv(1, 32, 5)
    h1, w1 = out_dim(H, 5, 2, 2, 2), out_dim(W, 5, 2, 2, 2)
    assert h1 % 2 == 0 and w1 % 2 == 0
    base = dict(conv=c1, C_tiles=tiles(1, pc), F_tiles=tiles(32, pf), KH=5, KW=5, stride=2,
                pad_l=2, pad_r=2, W_in=W, W_out=w1, relu_in=0, relu_out=0, pool=POOL_MAX,
                egress=1, name="conv1 5x5/2 + maxpool")
    if strip_rows and strip_rows < h1:
        assert strip_rows % 2 == 0
        strip_ids = []
        r = 0
        while r < h1:
            n = min(strip_rows, h1 - r)
            top = r * 2 - 2                   # first input row needed
            bot = (r + n - 1) * 2 + 2         # last input row needed
            in0, in1 = max(0, top), min(H - 1, bot)
            L = dict(base)
            L.update(H_in=in1 - in0 + 1, H_out=n, pad_t=in0 - top, pad_b=bot - in1,
                     src=("img", in0, in1 + 1), prefetch=1 if strip_ids else 0,
                     name="conv1 strip rows %d..%d" % (r, r + n - 1))
            hw.append(L)
            strip_ids.append(len(hw) - 1)
            r += n
        l1_src = ("cat", strip_ids)
    else:
        L = dict(base)
        L.update(H_in=H, H_out=h1, pad_t=2, pad_b=2, src=("img", 0, H))
        hw.append(L)
        l1_src = ("out", len(hw) - 1)

    h, w, c = h1 // 2, w1 // 2, 32
    src = l1_src
    for cout in (32, 64, 128):
        ho, wo = out_dim(h, 3, 2, 1, 1), out_dim(w, 3, 2, 1, 1)
        assert ho == out_dim(h, 1, 2, 0, 0) and wo == out_dim(w, 1, 2, 0, 0)
        ct, ft = tiles(c, pc), tiles(cout, pf)
        # shortcut 1x1 s2 -> SC buffer
        cs = new_conv(c, cout, 1)
        hw.append(dict(conv=cs, H_in=h, W_in=w, H_out=ho, W_out=wo, C_tiles=ct, F_tiles=ft,
                       KH=1, KW=1, stride=2, sc_write=1, egress=0, src=src,
                       name="block%d shortcut 1x1/2" % (cout // 32 if cout < 128 else 3)))
        # relu-in, 3x3 s2 pad1, relu-out (reuses the same input bank)
        ca = new_conv(c, cout, 3)
        hw.append(dict(conv=ca, H_in=h, W_in=w, H_out=ho, W_out=wo, C_tiles=ct, F_tiles=ft,
                       KH=3, KW=3, stride=2, pad_t=1, pad_b=1, pad_l=1, pad_r=1, relu_in=1,
                       relu_out=1, reuse=1, egress=1, src=None, name="block conv3x3/2"))
        # 3x3 s1 pad1 + shortcut, no relu
        cb = new_conv(cout, cout, 3)
        hw.append(dict(conv=cb, H_in=ho, W_in=wo, H_out=ho, W_out=wo, C_tiles=ft, F_tiles=ft,
                       KH=3, KW=3, stride=1, pad_t=1, pad_b=1, pad_l=1, pad_r=1, sc_add=1,
                       egress=1, src=("out", len(hw) - 1), name="block conv3x3/1 + add"))
        src = ("out", len(hw) - 1)
        h, w, c = ho, wo, cout

    # FC as a h x w convolution on the h x w map, relu-in, Bayesian layer
    cf = new_conv(c, fc_out, h)
    assert h == w
    hw.append(dict(conv=cf, H_in=h, W_in=w, H_out=1, W_out=1, C_tiles=tiles(c, pc),
                   F_tiles=tiles(fc_out, pf), KH=h, KW=w, stride=1, relu_in=1, egress=1,
                   src=src, name="fc %dx%d conv -> %d" % (h, w, fc_out)))
    for L in hw:
        for k in DESC:
            L.setdefault(k, 0)
    return convs, hw


def build_convnet(H, W, pc, pf, rng):
    """Conv-only test network (no pooling, no shortcut buffer): 5x5/2 pad 2,
    1x1/2, reuse-input 3x3/2 pad 1, 3x3/1 pad 1 with 4 filter tiles (cached
    layer N-B), FC as a full-map convolution."""
    convs, hw = [], []
    tiles = lambda n, p: (n + p - 1) // p

    def add(cin, cout, k, **kw):
        convs.append(dict(cin=cin, cout=cout, k=k))
        L = dict(conv=len(convs) - 1, C_tiles=tiles(cin, pc), F_tiles=tiles(cout, pf), KH=k, KW=k,
                 egress=1)
        L.update(kw)
        hw.append(L)

    h1, w1 = out_dim(H, 5, 2, 2, 2), out_dim(W, 5, 2, 2, 2)
    add(1, 32, 5, H_in=H, W_in=W, H_out=h1, W_out=w1, stride=2, pad_t=2, pad_b=2, pad_l=2, pad_r=2,
        relu_out=1, src=("img", 0, H), name="conv 5x5/2 pad2")
    h2, w2 = out_dim(h1, 1, 2, 0, 0), out_dim(w1, 1, 2, 0, 0)
    add(32, 32, 1, H_in=h1, W_in=w1, H_out=h2, W_out=w2, stride=2, src=("out", 0), name="conv 1x1/2")
    add(32, 32, 3, H_in=h1, W_in=w1, H_out=h2, W_out=w2, stride=2, pad_t=1, pad_b=1, pad_l=1, pad_r=1,
        relu_in=1, relu_out=1, reuse=1, src=None, name="reuse conv 3x3/2 pad1")
    add(32, 64, 3, H_in=h2, W_in=w2, H_out=h2, W_out=w2, stride=1, pad_t=1, pad_b=1, pad_l=1, pad_r=1,
        src=("out", 2), name="conv 3x3/1 pad1 (cached)")
    add(64, 2, h2, H_in=h2, W_in=w2, H_out=1, W_out=1, stride=1, relu_in=1, src=("out", 3),
        name="fc %dx%d conv" % (h2, w2))
    for L in hw:
        for k in DESC:
            L.setdefault(k, 0)
    return convs, hw


# ---------------------------------------------------------------------------
# Simulation of the accelerator
# ---------------------------------------------------------------------------
class Golden:
    def __init__(self, convs, hw, pc, pf, rng, n_lfsr=1, mask_per_tile=True):
        self.pc, self.pf = pc, pf
        self.convs, self.hw = convs, hw
        self.n_lfsr = n_lfsr
        self.mask_per_tile = mask_per_tile
        # Weights, scales, biases (padded to tile multiples)
        self.W, self.scale, self.bias = [], [], []
        waddr, baddr = 0, 0
        self.conv_wbase, self.conv_bbase = [], []
        for cv in convs:
            cp = -(-cv["cin"] // pc) * pc
            fp = -(-cv["cout"] // pf) * pf
            k = cv["k"]
            w = np.zeros((fp, cp, k, k), dtype=np.int64)
            fan_in = cv["cin"] * k * k
            amp = max(2, int(round(48 / np.sqrt(fan_in))))
            w[:cv["cout"], :cv["cin"]] = rng.integers(-amp, amp + 1, size=(cv["cout"], cv["cin"], k, k))
            self.W.append(w)
            sc = np.zeros(fp, dtype=np.int64)
            bi = np.zeros(fp, dtype=np.int64)
            sc[:cv["cout"]] = rng.integers(1, 4, size=cv["cout"])
            bi[:cv["cout"]] = rng.integers(-12, 13, size=cv["cout"])
            sc[cv["cout"]:] = 1
            self.scale.append(sc)
            self.bias.append(bi)
            self.conv_wbase.append(waddr)
            self.conv_bbase.append(baddr)
            waddr += (fp // pf) * k * k * (cp // pc)
            baddr += fp
        self.n_wwords, self.n_qp = waddr, baddr
        for L in hw:
            L["w_base"] = self.conv_wbase[L["conv"]]
            L["b_base"] = self.conv_bbase[L["conv"]]
        self.shift_set = {}

    def weight_image(self):
        """List of words (index = addr*PF + bank), each PC bytes."""
        pc, pf = self.pc, self.pf
        img = [np.zeros(pc, dtype=np.int64) for _ in range(self.n_wwords * pf)]
        for ci, cv in enumerate(self.convs):
            w = self.W[ci]
            fp, cp, k, _ = w.shape
            ct = cp // pc
            steps = k * k * ct
            for ft in range(fp // pf):
                for i in range(k):
                    for j in range(k):
                        for c in range(ct):
                            a = self.conv_wbase[ci] + ft * steps + (i * k + j) * ct + c
                            for f in range(pf):
                                img[a * pf + f] = w[ft * pf + f, c * pc:(c + 1) * pc, i, j]
        return img

    def qparam_image(self):
        out = []
        for ci in range(len(self.convs)):
            for s, b in zip(self.scale[ci], self.bias[ci]):
                out.append((int(s), int(b)))
        return out

    def run_layer(self, li, x, masked_input, sc_buf, masks):
        """li: 1-based hw layer index. Returns (premask, out, new_sc)."""
        L = self.hw[li - 1]
        ci = L["conv"]
        if L["relu_in"]:
            x = np.maximum(x, 0)
        acc = conv(x, self.W[ci], L)
        if ci not in self.shift_set:
            # choose the shift once per conv (all row strips of a conv share it)
            # so that activations use the INT8 range
            peak = np.abs(acc * self.scale[ci][:, None, None]).max(initial=1)
            sh = max(0, int(np.ceil(np.log2(max(peak, 1) / 90.0))))
            if masked_input:
                sh += self.n_lfsr
            self.shift_set[ci] = min(sh, 31)
            for H in self.hw:
                if H["conv"] == ci:
                    H["shift"] = self.shift_set[ci]
        sh = L["shift"]
        if masked_input:
            sh = max(0, sh - self.n_lfsr)
        y = requant(acc, self.scale[ci], self.bias[ci], sh)
        if L["relu_out"]:
            y = np.maximum(y, 0)
        if L["sc_add"]:
            assert sc_buf is not None and sc_buf.shape == y.shape
            y = sat8(y + sc_buf)
        y = pool2x2(y, L["pool"])
        new_sc = y.copy() if L["sc_write"] else None
        out = y
        if masks is not None:
            out = self.apply_masks(y, masks)
        return y, out, new_sc

    def apply_masks(self, y, masks):
        out = y.copy()
        ft = y.shape[0] // self.pf
        for t in range(ft):
            m = masks[t] if self.mask_per_tile else masks[0]
            out[t * self.pf:(t + 1) * self.pf] *= m[:, None, None]
        return out

    def run(self, image, N, B, S, seed):
        pf = self.pf
        ms = MaskStream(seed, pf, self.n_lfsr)
        det = N - B
        dram_in, egress, tags, results = [], [], [], []
        outs1 = {}
        ic = None
        red_sum = np.zeros(pf, dtype=np.int64)
        red_sq = np.zeros(pf, dtype=np.int64)
        final_beats = []
        for s in range(1, S + 1):
            outs = {}
            sc_buf = None
            first = 1 if s == 1 else det + 1
            last_in = None
            for li in range(first, N + 1):
                L = self.hw[li - 1]
                masked_in = B > 0 and li > det
                # ---- input ------------------------------------------------
                if s > 1 and li == det + 1:
                    nm = L["C_tiles"] if self.mask_per_tile else 1
                    masks = [ms.next_word() for _ in range(nm)]
                    x = self.apply_masks(ic, masks)
                elif L["reuse"]:
                    x = last_in
                else:
                    x = self.fetch(L["src"], outs, image)
                    dram_in += to_beats(x, self.pc)
                last_in = x
                # ---- compute ----------------------------------------------
                mcd = B > 0 and det <= li < N
                masks = None
                if mcd:
                    nm = L["F_tiles"] if self.mask_per_tile else 1
                    masks = [ms.next_word() for _ in range(nm)]
                pre, out, new_sc = self.run_layer(li, x, masked_in, sc_buf, masks)
                if new_sc is not None:
                    sc_buf = new_sc
                if s == 1 and li == det:
                    ic = pre.copy()
                outs[li] = out
                if L["egress"]:
                    bl = to_beats(out, pf)
                    egress += bl
                    tags += [(s << 8) | li] * len(bl)
                if li == N:
                    fb = to_beats(out, pf)
                    assert len(fb) == 1, "final layer must produce one beat per sample"
                    final_beats.append(fb[0])
            # reducer statistics after s samples
            red_sum = red_sum + final_beats[-1]
            red_sq = red_sq + final_beats[-1] ** 2
            q = np.abs(red_sum) // s
            mean = np.where(red_sum < 0, -q, q)
            var = (red_sq // s - mean * mean) & 0xFFFF
            results.append((mean.copy(), var.copy()))
        self.final_beats = final_beats
        return dram_in, egress, tags, results

    def fetch(self, src, outs, image):
        kind = src[0]
        if kind == "img":
            r0, r1 = src[1], src[2]
            return image[:, r0:r1, :]
        if kind == "out":
            return outs[src[1] + 1]
        if kind == "cat":
            return np.concatenate([outs[i + 1] for i in src[1]], axis=1)
        raise ValueError(src)


# ---------------------------------------------------------------------------
# Read address generator reference (unit test of Stage 1)
# ---------------------------------------------------------------------------
RAG_CASES = [
    # H_in W_in C_tiles H_out W_out F_tiles KH KW stride pad_t pad_l w_base relu_in  (comment)
    dict(H_in=6, W_in=5, C_tiles=2, H_out=6, W_out=5, F_tiles=2, KH=3, KW=3, stride=1, pad_t=1, pad_l=1, w_base=3, relu_in=0),   # 3x3 s1 pad1, 2 tiles
    dict(H_in=9, W_in=8, C_tiles=1, H_out=5, W_out=4, F_tiles=2, KH=5, KW=5, stride=2, pad_t=2, pad_l=2, w_base=0, relu_in=0),   # 5x5 s2 pad2
    dict(H_in=7, W_in=7, C_tiles=3, H_out=4, W_out=4, F_tiles=1, KH=3, KW=3, stride=2, pad_t=1, pad_l=1, w_base=17, relu_in=1),  # 3x3 s2 pad1, relu_in
    dict(H_in=7, W_in=6, C_tiles=2, H_out=4, W_out=3, F_tiles=3, KH=1, KW=1, stride=2, pad_t=0, pad_l=0, w_base=40, relu_in=0),  # 1x1 s2, 3 tiles
    dict(H_in=5, W_in=5, C_tiles=1, H_out=5, W_out=5, F_tiles=1, KH=7, KW=7, stride=1, pad_t=3, pad_l=3, w_base=5, relu_in=0),   # 7x7 s1 pad3
    dict(H_in=7, W_in=6, C_tiles=1, H_out=2, W_out=3, F_tiles=2, KH=5, KW=5, stride=2, pad_t=0, pad_l=2, w_base=9, relu_in=0),   # row strip, no top pad
    dict(H_in=4, W_in=4, C_tiles=2, H_out=1, W_out=1, F_tiles=1, KH=4, KW=4, stride=1, pad_t=0, pad_l=0, w_base=2, relu_in=0),   # FC as full-map conv
    dict(H_in=10, W_in=9, C_tiles=1, H_out=3, W_out=3, F_tiles=1, KH=3, KW=3, stride=4, pad_t=1, pad_l=0, w_base=0, relu_in=0),  # stride 4
]


def rag_sequence(c):
    """Every read the RAG issues: (pad, addr, w_addr, f_tile, window_done)."""
    out = []
    steps = c["KH"] * c["KW"] * c["C_tiles"]
    for ft in range(c["F_tiles"]):
        for ho in range(c["H_out"]):
            for wo in range(c["W_out"]):
                step = 0
                for kh in range(c["KH"]):
                    for kw in range(c["KW"]):
                        for ct in range(c["C_tiles"]):
                            hi = ho * c["stride"] + kh - c["pad_t"]
                            wi = wo * c["stride"] + kw - c["pad_l"]
                            pad = not (0 <= hi < c["H_in"] and 0 <= wi < c["W_in"])
                            addr = 0 if pad else (ct * c["H_in"] + hi) * c["W_in"] + wi
                            wd = (kh == c["KH"] - 1 and kw == c["KW"] - 1 and ct == c["C_tiles"] - 1)
                            out.append((int(pad), addr, c["w_base"] + ft * steps + step, ft, int(wd)))
                            step += 1
    return out


def write_rag_test(outdir):
    os.makedirs(outdir, exist_ok=True)
    cfg, exp, cnt = [], [], []
    for c in RAG_CASES:
        d = dict(c)
        d["shift"] = 0
        cfg.append("%040x" % pack_desc(d))
        seq = rag_sequence(c)
        cnt.append("%08x" % len(seq))
        for pad, addr, wa, ft, wd in seq:
            exp.append("%012x" % ((wd << 47) | (ft << 37) | (wa << 21) | (pad << 20) | addr))
    write_lines(os.path.join(outdir, "rag_cfg.hex"), cfg)
    write_lines(os.path.join(outdir, "rag_exp.hex"), exp)
    write_lines(os.path.join(outdir, "rag_cnt.hex"), cnt)
    with open(os.path.join(outdir, "rag_cfg.vh"), "w") as f:
        f.write("`define RAG_NCASES %d\n`define RAG_NREADS %d\n" % (len(RAG_CASES), len(exp)))
        for n in ("cfg", "exp", "cnt"):
            f.write("`define RAG_F_%s \"%s\"\n" % (n.upper(), os.path.join(outdir, "rag_%s.hex" % n).replace("\\", "/")))
    print("RAG test: %d cases, %d reads -> %s" % (len(RAG_CASES), len(exp), outdir))


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_lines(path, lines, pad=False):
    if pad:  # one spare word so the testbench can size arrays [0:count]
        lines = lines + [lines[-1] if lines else "0"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="mini", choices=["mini", "full", "custom", "convnet"])
    ap.add_argument("--H", type=int, default=0)
    ap.add_argument("--W", type=int, default=0)
    ap.add_argument("--pc", type=int, default=16)
    ap.add_argument("--pf", type=int, default=16)
    ap.add_argument("--S", type=int, default=4)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0x1D2C3B4A59687706F5E4D3C2B1A09788)
    ap.add_argument("--rng", type=int, default=7)
    ap.add_argument("--strip-rows", type=int, default=0)
    ap.add_argument("--ic-depth", type=int, default=0,
                    help="force a smaller IC (power of two) to test U-Tagging spills")
    ap.add_argument("--mask-per-layer", action="store_true",
                    help="Step 3 RTL semantics: one mask word per layer instead of per filter tile")
    ap.add_argument("--out", default="sim/dronet_mini")
    ap.add_argument("--rag-test", action="store_true", help="write the Stage 1 RAG unit-test vectors to --out")
    a = ap.parse_args()
    if a.rag_test:
        write_rag_test(a.out)
        return 0

    H = a.H or {"mini": 40, "full": 200, "custom": 40, "convnet": 20}[a.preset]
    W = a.W or H
    rng = np.random.default_rng(a.rng)
    if a.preset == "convnet":
        convs, hw = build_convnet(H, W, a.pc, a.pf, rng)
    else:
        convs, hw = build_dronet(H, W, a.pc, a.pf, rng, strip_rows=a.strip_rows)
    g = Golden(convs, hw, a.pc, a.pf, rng, mask_per_tile=not a.mask_per_layer)
    N = len(hw)
    image = np.zeros((a.pc, H, W), dtype=np.int64)
    image[0] = rng.integers(-128, 128, size=(H, W))
    dram_in, egress, tags, results = g.run(image, N, a.B, a.S, a.seed)

    # memory sizes the testbench must instantiate
    ram_need = max(L["H_in"] * L["W_in"] * L["C_tiles"] for L in hw)
    ram_depth = 1 << max(10, (ram_need - 1).bit_length())
    det = N - a.B
    ic_need = hw[det - 1]["F_tiles"] * (hw[det - 1]["H_out"] // (2 if hw[det - 1]["pool"] else 1)) * \
        (hw[det - 1]["W_out"] // (2 if hw[det - 1]["pool"] else 1))
    sc_need = max([(L["F_tiles"] * L["H_out"] * L["W_out"]) for L in hw if L["sc_write"]] + [1])
    wdepth = 1 << max(10, (g.n_wwords - 1).bit_length())
    bdepth = 1 << max(8, (g.n_qp - 1).bit_length())
    # pooling line buffer holds MAX_POOL_W/2 pair results: MAX_POOL_W = widest pooled conv row
    max_pool_w = max([L["W_out"] for L in hw if L["pool"]] + [2])

    os.makedirs(a.out, exist_ok=True)
    o = lambda n: os.path.join(a.out, n).replace("\\", "/")
    descs = ["%040x" % 0] + ["%040x" % pack_desc(L) for L in hw]
    write_lines(o("desc.hex"), descs)
    write_lines(o("weights.hex"), [beat_hex(w) for w in g.weight_image()])
    write_lines(o("qparams.hex"), ["%04x%08x" % (s & 0xFFFF, b & 0xFFFFFFFF) for s, b in g.qparam_image()])
    write_lines(o("dram_in.hex"), [beat_hex(b) for b in dram_in], pad=True)
    write_lines(o("egress.hex"), [beat_hex(b) for b in egress], pad=True)
    write_lines(o("egress_tag.hex"), ["%04x" % t for t in tags], pad=True)
    res = []
    for mean, var in results:
        res.append(beat_hex(mean, 8))
        res.append(beat_hex(var, 16))
    write_lines(o("result.hex"), res)

    cfg = [
        "// generated by scripts/dronet_golden.py -- do not edit",
        "`define TB_PC %d" % a.pc, "`define TB_PF %d" % a.pf,
        "`define TB_N %d" % N, "`define TB_B %d" % a.B, "`define TB_S %d" % a.S,
        "`define TB_SEED 128'h%032x" % a.seed,
        "`define TB_RAM_DEPTH %d" % ram_depth,
        "`define TB_WEIGHT_DEPTH %d" % wdepth, "`define TB_BIAS_DEPTH %d" % bdepth,
        "`define TB_IC_DEPTH %d" % (a.ic_depth if a.ic_depth else max(16, 1 << (ic_need - 1).bit_length())),
        "`define TB_SC_DEPTH %d" % max(16, sc_need),
        "`define TB_MAX_POOL_W %d" % max_pool_w,
        "`define TB_N_WWORDS %d" % g.n_wwords, "`define TB_N_QP %d" % g.n_qp,
        "`define TB_N_IN %d" % len(dram_in), "`define TB_N_OUT %d" % len(egress),
        "`define TB_F_DESC \"%s\"" % o("desc.hex"),
        "`define TB_F_WEIGHTS \"%s\"" % o("weights.hex"),
        "`define TB_F_QPARAMS \"%s\"" % o("qparams.hex"),
        "`define TB_F_DRAM_IN \"%s\"" % o("dram_in.hex"),
        "`define TB_F_EGRESS \"%s\"" % o("egress.hex"),
        "`define TB_F_EGRESS_TAG \"%s\"" % o("egress_tag.hex"),
        "`define TB_F_RESULT \"%s\"" % o("result.hex"),
        "`define TB_NAME \"%s %dx%d PC=%d PF=%d N=%d B=%d S=%d\"" % (a.preset, H, W, a.pc, a.pf, N, a.B, a.S),
    ]
    write_lines(o("tb_cfg.vh"), cfg)

    with open(o("layers.txt"), "w") as f:
        f.write("%s  %dx%d  PC=%d PF=%d  N=%d B=%d S=%d\n" % (a.preset, H, W, a.pc, a.pf, N, a.B, a.S))
        for i, L in enumerate(hw, 1):
            f.write("%2d %-28s in %3dx%3dx%2d  out %3dx%3dx%2d  k%dx%d s%d pad t%d l%d  shift %2d  "
                    "relu_in %d relu_out %d pool %d scw %d sca %d reuse %d egress %d prefetch %d\n" % (
                        i, L["name"], L["H_in"], L["W_in"], L["C_tiles"], L["H_out"], L["W_out"],
                        L["F_tiles"], L["KH"], L["KW"], L["stride"], L["pad_t"], L["pad_l"], L["shift"],
                        L["relu_in"], L["relu_out"], L["pool"], L["sc_write"], L["sc_add"], L["reuse"],
                        L["egress"], L["prefetch"]))
        f.write("dram beats in %d, egress beats %d, weight words %d, qparams %d, RAM_DEPTH %d\n" % (
            len(dram_in), len(egress), g.n_wwords, g.n_qp, ram_depth))
        for s, (m, v) in enumerate(results, 1):
            f.write("after %d samples: mean[0..1] = %d %d  var[0..1] = %d %d\n" % (s, m[0], m[1], v[0], v[1]))
    print(open(o("layers.txt")).read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
