"""
Step 1 of the benchmarking suite: extract a ResNet-18 workload for the accelerator.

  - Loads torchvision ResNet-18 (ImageNet weights).
  - Builds a deterministic synthetic street frame with a pedestrian (no camera data ships with
    the repository), runs it through the real ResNet-18 stem (conv1 -> bn1 -> ReLU -> maxpool)
    and takes the 4x4x64 activation tile covering the pedestrian.
  - Takes four C = F = 64 layers of residual stage layer1 (layer1[0].conv1/conv2,
    layer1[1].conv1/conv2), folds BatchNorm into the weights and keeps the centre tap of each
    3x3 kernel: the RTL's read address generator has no zero padding, so the hardware workload
    uses 1x1 convolutions.
  - INT8 symmetric linear quantization (S = max|.| / 127) of weights and activations, and a
    per-layer power-of-two requantization shift calibrated on the tile.

Outputs (data/):
  real_input_frame.hex     16 lines x 512 bit, one pixel per line, channel 63 ... 0 (big-endian),
                           raster order = data_ingress_engine.v map M(l,h,w,c) with C_tiles = 1
  real_layer_weights.hex   4 layers x 64 filters, one filter per line, channel 63 ... 0
  benchmark_config.vh      Workload defines for test_benches/tb_benchmark.v
  benchmark_workload.json  Provenance: layers, scales, shifts, tile position
  synthetic_frame.png      The input frame (for the report)

Usage:  venv/Scripts/python.exe scripts/export_resnet_hex.py
"""

import json
import math
import os
import sys

import numpy as np
import torch
import torchvision.models as models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bcnn_ref_model as ref  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

TILE = 4
LAYERS = [("layer1.0.conv1", "layer1.0.bn1"), ("layer1.0.conv2", "layer1.0.bn2"),
          ("layer1.1.conv1", "layer1.1.bn1"), ("layer1.1.conv2", "layer1.1.bn2")]
# Accelerator schedule for the tile: N = 4 layers, last B = 2 Bayesian (MCD on outputs of layers 2, 3)
N_LAYERS, B_LAYERS, S_SAMPLES = 4, 2, 20
RELU = [1, 1, 1, 0]
POOL = [0, 0, 1, 1]          # layer 3: 16 -> 4 pixels, layer 4: 4 -> 1 (one 64-wide output vector)
GEOM = [(4, 4), (4, 4), (4, 4), (2, 2)]


def synthetic_frame(seed=7):
    """224x224 RGB street scene with a pedestrian, deterministic."""
    rng = np.random.default_rng(seed)
    h = w = 224
    yy, xx = np.mgrid[0:h, 0:w] / 224.0
    img = np.zeros((h, w, 3))
    img[..., 0] = 0.55 + 0.25 * yy                     # sky-to-ground gradient
    img[..., 1] = 0.62 + 0.15 * yy
    img[..., 2] = 0.80 - 0.35 * yy
    road = yy > 0.62
    img[road] = [0.32, 0.32, 0.34]
    img[road & (np.abs(xx - 0.5) < 0.01)] = [0.9, 0.9, 0.85]   # lane marking
    for x0, x1, top in [(0.02, 0.22, 0.25), (0.78, 0.98, 0.30)]:  # buildings
        m = (xx > x0) & (xx < x1) & (yy > top) & (yy < 0.62)
        img[m] = [0.55, 0.45, 0.40]
        win = m & ((np.floor(xx * 60) % 4) == 0) & ((np.floor(yy * 60) % 5) == 0)
        img[win] = [0.95, 0.85, 0.45]
    cx = 0.53                                          # pedestrian
    head = (xx - cx) ** 2 + (yy - 0.36) ** 2 < 0.028 ** 2
    torso = (np.abs(xx - cx) < 0.045) & (yy > 0.39) & (yy < 0.56)
    legs = (np.abs(np.abs(xx - cx) - 0.022) < 0.014) & (yy > 0.56) & (yy < 0.72)
    arms = (np.abs(np.abs(xx - cx) - 0.058) < 0.011) & (yy > 0.40) & (yy < 0.53)
    img[head] = [0.85, 0.65, 0.52]
    img[torso | arms] = [0.75, 0.12, 0.10]
    img[torso & ((np.floor(yy * 120) % 3) == 0)] = [0.55, 0.08, 0.08]   # jacket texture
    img[legs] = [0.12, 0.15, 0.35]
    img += rng.normal(0, 0.02, img.shape)
    return np.clip(img, 0, 1).astype(np.float32), (cx, 0.48)


def quant_sym(t):
    s = float(np.abs(t).max()) / 127.0
    return np.clip(np.round(t / s), -128, 127).astype(np.int64), s


def main():
    os.makedirs(DATA, exist_ok=True)
    torch.manual_seed(0)
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).eval()
    mods = dict(net.named_modules())

    img, (pcx, pcy) = synthetic_frame()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.imsave(os.path.join(DATA, "synthetic_frame.png"), img)
    except Exception:
        pass
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = torch.from_numpy(((img - mean) / std).transpose(2, 0, 1)).unsqueeze(0)

    with torch.inference_mode():
        stem = net.maxpool(net.relu(net.bn1(net.conv1(x))))[0]          # [64, 56, 56]
    # 4x4 tile centred on the pedestrian (feature stride 4)
    r0 = int(pcy * 56) - TILE // 2
    c0 = int(pcx * 56) - TILE // 2
    tile = stem[:, r0:r0 + TILE, c0:c0 + TILE].permute(1, 2, 0).reshape(-1, 64).numpy()   # raster h, w
    x_int, a_scale = quant_sym(tile)

    weights, w_scales = [], []
    for conv_name, bn_name in LAYERS:
        conv, bn = mods[conv_name], mods[bn_name]
        gamma = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().numpy()
        w = conv.weight.detach().numpy()[:, :, 1, 1] * gamma[:, None]   # BN-folded centre tap [F, C]
        wq, s = quant_sym(w)
        weights.append(wq)
        w_scales.append(s)

    # Calibrate the requantization shift of each layer on the (unmasked) tile
    cfgs, h = [], x_int
    for li in range(N_LAYERS):
        acc = h @ weights[li].T
        shift = max(0, math.ceil(math.log2(max(1, int(np.abs(acc).max())) / 127.0)))
        cfg = dict(scale=1, shift=shift, bias=0, relu=RELU[li], pool=POOL[li])
        cfgs.append(cfg)
        h = ref.layer_forward(h, weights[li], cfg)

    ref.write_hex_lines(os.path.join(DATA, "real_input_frame.hex"), x_int)
    ref.write_hex_lines(os.path.join(DATA, "real_layer_weights.hex"), np.concatenate(weights, axis=0))

    with open(os.path.join(DATA, "benchmark_config.vh"), "w") as fh:
        fh.write("// Generated by scripts/export_resnet_hex.py - ResNet-18 tile workload for tb_benchmark.v\n")
        fh.write("`define BM_N %d\n`define BM_B %d\n`define BM_S %d\n" % (N_LAYERS, B_LAYERS, S_SAMPLES))
        fh.write("`define BM_NPIX %d\n`define BM_NLINES_W %d\n" % (TILE * TILE, N_LAYERS * 64))
        for li in range(N_LAYERS):
            n = li + 1
            fh.write("`define BM_H%d %d\n`define BM_W%d %d\n" % (n, GEOM[li][0], n, GEOM[li][1]))
            fh.write("`define BM_RELU%d %d\n`define BM_POOL%d %d\n" % (n, RELU[li], n, POOL[li]))
            fh.write("`define BM_SHIFT%d %d\n" % (n, cfgs[li]["shift"]))

    workload = dict(
        model="torchvision resnet18, ResNet18_Weights.DEFAULT (ImageNet)",
        input="synthetic 224x224 street frame with pedestrian (data/synthetic_frame.png), ImageNet normalisation",
        tile=dict(source="stem output conv1-bn1-relu-maxpool [64, 56, 56]", row=r0, col=c0, size=TILE,
                  activation_scale=a_scale, int8_min=int(x_int.min()), int8_max=int(x_int.max()),
                  int4_fraction=float(((x_int >= -8) & (x_int <= 7)).mean())),
        layers=[dict(source=c, bn=b, kernel="3x3 centre tap, BN scale folded", weight_scale=w_scales[i],
                     shift=cfgs[i]["shift"], relu=RELU[i], pool=POOL[i], geometry=list(GEOM[i]))
                for i, (c, b) in enumerate(LAYERS)],
        schedule=dict(N=N_LAYERS, B=B_LAYERS, S=S_SAMPLES, mcd="filter-wise, keep p = 0.5 (N_LFSR = 1)"),
        note="BatchNorm biases are not representable (per-layer quant_bias only) and are dropped.",
    )
    with open(os.path.join(DATA, "benchmark_workload.json"), "w") as fh:
        json.dump(workload, fh, indent=2)

    print("tile rows %d..%d cols %d..%d, activation scale %.4f, INT8 range [%d, %d], %.0f%% within INT4"
          % (r0, r0 + TILE - 1, c0, c0 + TILE - 1, a_scale, x_int.min(), x_int.max(),
             100 * workload["tile"]["int4_fraction"]))
    for i, (c, _) in enumerate(LAYERS):
        print("  L%d %-15s weight scale %.5f  shift %d" % (i + 1, c, w_scales[i], cfgs[i]["shift"]))
    print("wrote data/real_input_frame.hex, data/real_layer_weights.hex, data/benchmark_config.vh, "
          "data/benchmark_workload.json")


if __name__ == "__main__":
    main()
