"""
Bit-exact Python reference model of the BayesCNN accelerator datapath (rtl/bcnn_top.v),
shared by the benchmarking scripts.

It reproduces, for 1x1 convolution layers on a single tile:
  - Stage 2 masks: the 128-bit LFSR stream (taps 127/125/100/98, default seed) packed into
    64-bit words exactly as sipo_shift_reg.v / mask_fifo.v deliver them, consumed in order;
  - Stage 3: INT8 x INT8 MAC, 32-bit accumulate, linear quantizer (scale, shift, bias),
    saturation to [-128, 127], optional ReLU;
  - Stage 4: average pooling over POOL_WIN consecutive pixels, filter-wise MCD masking;
  - Stage 5: intermediate-layer caching (IC) with replay for samples 2..S, the output
    reducer (trunc mean, floor variance) and the early-exit convergence rule;
  - UAMH: UMPS line lengths, U-Tagging tags / admission / spills, and the resulting
    IC telemetry.
"""

import numpy as np

NCH = 64
DATA_MIN, DATA_MAX = -128, 127
INT4_MIN, INT4_MAX = -8, 7
POOL_WIN = 4
LFSR_SEED = 0xACE1BEEFCAFE123456789ABCDEF01357
LFSR_TAPS = (127, 125, 100, 98)

# Package defaults (rtl/bcnn_pkg.vh)
UMPS_TAU = 16
UTAG_ZERO_THRESH = 4
UTAG_HIGH_COUNT = 8
UTAG_CAP_PCT = 80
EE_EPS = 4
EE_MIN = 4
EE_K = 2


class MaskStream:
    """64-bit Bernoulli mask words in the order the Stage 2 FIFO hands them out (N_LFSR = 1)."""

    def __init__(self, seed=LFSR_SEED):
        self.state = seed

    def next_word(self):
        word = 0
        st = self.state
        for _ in range(64):
            out = (st >> 127) & 1
            fb = 0
            for t in LFSR_TAPS:
                fb ^= (st >> t) & 1
            st = ((st << 1) | fb) & ((1 << 128) - 1)
            word = (word << 1) | out
        self.state = st
        return word


def mask_vector(word):
    return np.array([(word >> f) & 1 for f in range(NCH)], dtype=np.int64)


def quantize(acc, scale, shift, bias, relu):
    v = (acc * scale + (bias << shift)) >> shift          # arithmetic shift == floor
    v = np.clip(v, DATA_MIN, DATA_MAX)
    if relu:
        v = np.maximum(v, 0)
    return v


def layer_forward(x, w, cfg):
    """x: [npix, 64] int, w: [64 filters, 64 channels] int, cfg: dict(scale, shift, bias, relu, pool)."""
    acc = x.astype(np.int64) @ w.astype(np.int64).T
    y = quantize(acc, cfg["scale"], cfg["shift"], cfg["bias"], cfg["relu"])
    if cfg["pool"]:
        y = y.reshape(-1, POOL_WIN, NCH).sum(axis=1) >> 2
    return y


def running_stats(finals):
    """Mean / variance exactly as output_reducer.v computes them over the given samples."""
    arr = np.array(finals, dtype=np.int64)
    s = len(finals)
    tot = arr.sum(axis=0)
    mean = np.where(tot >= 0, tot // s, -((-tot) // s))       # trunc toward zero
    var = (arr * arr).sum(axis=0) // s - mean * mean
    return mean, var


def line_tag_and_len(line, umps_on, tau=UMPS_TAU):
    low = (line >= INT4_MIN) & (line <= INT4_MAX) & (np.abs(line) <= tau)
    active = int((np.abs(line) > UTAG_ZERO_THRESH).sum())
    high = int((~low).sum())
    tag = 0 if active == 0 else (2 if high >= UTAG_HIGH_COUNT else 1)
    pairs = low[0::2] & low[1::2]
    length = NCH - int(pairs.sum()) if umps_on else NCH
    return tag, length


def admission(lines, ic_depth, umps_on, utag_on):
    """Golden UMPS / U-Tagging admission for the cached layer, in write order."""
    cap = ic_depth * NCH
    occ = n = spills = hi = lo = 0
    directory = []
    for line in lines:
        tag, length = line_tag_and_len(line, umps_on)
        full = occ > cap - NCH or n == 2 * ic_depth
        if utag_on and occ >= (cap * UTAG_CAP_PCT) // 100 and tag == 0:
            admit = False
        else:
            admit = not full
        if admit:
            occ += length
            n += 1
            hi += int(utag_on and tag == 2)
        else:
            if not utag_on:
                raise ValueError("baseline IC overflow: map does not fit IC_RAM_DEPTH")
            spills += 1
            lo += int(tag != 2)
        directory.append(admit)
    return dict(ic_lines=n, ic_bytes=occ, spills=spills, high_u_cached=hi, low_u_bypassed=lo, directory=directory)


def run_inference(x0, weights, cfgs, N, B, S, ic_depth, umps=False, utag=False, ee=False,
                  ee_eps=EE_EPS, ee_min=EE_MIN, ee_k=EE_K):
    """Simulate one inference of the accelerator schedule; returns outputs, telemetry and traffic."""
    masks = MaskStream()
    det = N - B
    finals, deltas = [], []
    traffic = dict(dram_in_beats=0, weight_words=0, egress_beats=0, spill_write_beats=0, spill_read_beats=0)
    layers_run = 0
    s_exit = S
    stable = 0
    prev_var = np.zeros(NCH, dtype=np.int64)
    cached, adm = None, None

    s = 0
    while s < s_exit:
        s += 1
        first = 1 if s == 1 else det + 1
        x = x0 if s == 1 else None
        if s > 1:
            m = mask_vector(masks.next_word())                    # replay dropout pop
            x = cached * m
            traffic["spill_read_beats"] += adm["spills"]
        for l in range(first, N + 1):
            if not (s > 1 and l == det + 1):
                traffic["dram_in_beats"] += len(x)
            traffic["weight_words"] += 1
            layers_run += 1
            y = layer_forward(x, weights[l - 1], cfgs[l - 1])
            if s == 1 and l == det:
                cached = y.copy()
                adm = admission(list(cached), ic_depth, umps, utag)
                traffic["spill_write_beats"] = adm["spills"]
            if det <= l < N:
                y = y * mask_vector(masks.next_word())            # Stage 4 pop at compute start
            traffic["egress_beats"] += len(y)
            x = y
        finals.append(x[0].copy())
        _, var = running_stats(finals)
        delta = int(np.abs(var - prev_var).max()) if s > 1 else 0
        deltas.append(delta)
        prev_var = var
        if s < S:
            stable = stable + 1 if (ee and s > 1 and s >= ee_min and delta <= ee_eps) else 0
            if stable >= ee_k:
                s_exit = s
    mean, var = running_stats(finals)
    return dict(finals=finals, mean=mean, var=var, s_actual=s, early_exit=s < S, deltas=deltas,
                layers_run=layers_run, traffic=traffic, **{k: v for k, v in adm.items() if k != "directory"})


def read_hex_lines(path):
    """512-bit big-endian hex lines (channel 63 first) -> [lines, 64] signed int array."""
    rows = []
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            b = bytes.fromhex(ln)[::-1]                           # byte 0 = channel 0
            rows.append(np.frombuffer(b, dtype=np.int8).astype(np.int64))
    return np.array(rows)


def write_hex_lines(path, arr):
    with open(path, "w") as fh:
        for row in arr:
            b = np.asarray(row, dtype=np.int64).astype(np.int8).tobytes()[::-1]
            fh.write(b.hex().upper() + "\n")
