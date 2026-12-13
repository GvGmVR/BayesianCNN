"""
Step 2 of the benchmarking suite: software Cases 1 and 2 on the laptop CPU (PyTorch).

Two workloads are measured:

A. Full Bayesian ResNet-18 (224x224 synthetic street frame, ImageNet weights)
   MC Dropout (p = 0.25, Dropout2d on the input of the final residual block layer4[1] and
   dropout before the classifier); the last B "layers" = layer4[1] + avgpool + fc.
   Case 1  naive:      S = 20 complete forward passes.
   Case 2  optimized:  intermediate-layer caching (trunk conv1..layer4[0] run once, its output
                       cached) + replay of the Bayesian head + early exit on the per-class running
                       variance of the softmax output (delta <= eps for K = 2 passes, s >= S_min = 4).
   Both cases seed every pass identically, so their per-pass outputs are identical; Case 2 only
   skips work.

B. Matched tile workload (exactly what the hardware runs, see export_resnet_hex.py)
   The 4-layer ResNet-18 1x1 tile network in PyTorch, using the hardware's INT8 arithmetic and the
   exact Stage 2 dropout masks. Case 1 runs every layer for all S samples; Case 2 caches layer N-B
   and applies the hardware early-exit rule (eps = 40). Outputs are verified bit-exact against
   the reference model; these latencies are the like-for-like comparison with Cases 3 and 4.

Output: data/software_benchmark.json
Usage:  venv/Scripts/python.exe scripts/evaluate_cpu_bcnn.py
"""

import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bcnn_ref_model as ref  # noqa: E402
from export_resnet_hex import synthetic_frame  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

S = 20
P_DROP = 0.25
EPS_FULL = 1e-4          # fixed before measuring; sweep reported separately
S_MIN, K = 4, 2
TRIALS = 7
TILE_REPS = 300
TILE_EPS = 40            # same rule and threshold as hardware Case 4
SEED_BASE = 1000


def cpu_name():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor()


# ----------------------------------------------------------------------------
# A. Full Bayesian ResNet-18
# ----------------------------------------------------------------------------
class BayesResNet18(nn.Module):
    def __init__(self, p):
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).eval()
        self.trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3,
                                   net.layer4[0])
        self.drop_in = nn.Dropout2d(p)
        self.block = net.layer4[1]
        self.pool = net.avgpool
        self.drop_fc = nn.Dropout(p)
        self.fc = net.fc

    def head(self, h):
        h = self.block(self.drop_in(h))
        return self.fc(self.drop_fc(torch.flatten(self.pool(h), 1)))

    def forward(self, x):
        return self.head(self.trunk(x))

    def mc_mode(self):
        self.eval()
        self.drop_in.train()
        self.drop_fc.train()
        return self


def converge_rule(prob_history, eps):
    """Exit sample under the convergence rule (same structure as the hardware monitor)."""
    stable, prev = 0, None
    for s in range(1, len(prob_history) + 1):
        var = np.var(np.array(prob_history[:s]), axis=0)
        delta = float(np.abs(var - prev).max()) if prev is not None else 0.0
        prev = var
        if s < S:
            stable = stable + 1 if (s > 1 and s >= S_MIN and delta <= eps) else 0
            if stable >= K:
                return s
    return len(prob_history)


def summarize(probs):
    p = np.array(probs)
    mean = p.mean(axis=0)
    ent = float(-(mean * np.log(mean + 1e-12)).sum())
    exp_ent = float(np.mean([-(q * np.log(q + 1e-12)).sum() for q in p]))
    top = int(mean.argmax())
    return dict(top1=top, top1_prob=float(mean[top]), predictive_entropy=ent, mutual_information=ent - exp_ent,
                mean_class_variance=float(p.var(axis=0).mean()), top1_variance=float(p[:, top].var()))


def full_model():
    torch.set_grad_enabled(False)
    model = BayesResNet18(P_DROP).mc_mode()
    labels = models.ResNet18_Weights.DEFAULT.meta["categories"]
    img, _ = synthetic_frame()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = torch.from_numpy(((img - mean) / std).transpose(2, 0, 1)).unsqueeze(0).contiguous()

    def case1():
        probs = []
        for s in range(1, S + 1):
            torch.manual_seed(SEED_BASE + s)
            probs.append(torch.softmax(model(x), 1)[0].numpy())
        return probs

    def case2():
        cache = model.trunk(x)
        probs, stable, prev = [], 0, None
        for s in range(1, S + 1):
            torch.manual_seed(SEED_BASE + s)
            probs.append(torch.softmax(model.head(cache), 1)[0].numpy())
            var = np.var(np.array(probs), axis=0)
            delta = float(np.abs(var - prev).max()) if prev is not None else 0.0
            prev = var
            if s < S:
                stable = stable + 1 if (s > 1 and s >= S_MIN and delta <= EPS_FULL) else 0
                if stable >= K:
                    break
        return probs, cache

    case1(), case2()                                        # warm-up
    t1, t2 = [], []
    for _ in range(TRIALS):
        t0 = time.perf_counter(); p1 = case1(); t1.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); p2, cache = case2(); t2.append((time.perf_counter() - t0) * 1e3)

    # Component timings for the threshold sweep estimate
    tt, th = [], []
    for _ in range(TRIALS):
        t0 = time.perf_counter(); c = model.trunk(x); tt.append((time.perf_counter() - t0) * 1e3)
        torch.manual_seed(SEED_BASE)
        t0 = time.perf_counter(); model.head(c); th.append((time.perf_counter() - t0) * 1e3)
    trunk_ms, head_ms = statistics.median(tt), statistics.median(th)

    identical = all(np.array_equal(a, b) for a, b in zip(p1, p2))
    s2 = len(p2)
    trace = [float(np.var(np.array(p1[:s]), axis=0).mean()) for s in range(1, S + 1)]
    deltas = [0.0] + [float(np.abs(np.var(np.array(p1[:s]), axis=0) - np.var(np.array(p1[:s - 1]), axis=0)).max())
                      for s in range(2, S + 1)]
    sweep = []
    for eps in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4):
        se = converge_rule(p1, eps)
        sweep.append(dict(eps=eps, samples_executed=se, est_latency_ms=trunk_ms + se * head_ms,
                          top1_matches_full_S=int(np.array(p1[:se]).mean(0).argmax()) == int(np.array(p1).mean(0).argmax())))
    r1, r2 = summarize(p1), summarize(p2)
    for r in (r1, r2):
        r["top1_label"] = labels[r["top1"]]
    return dict(
        model="Bayesian ResNet-18 (torchvision ImageNet weights), MC Dropout p=%.2f on layer4[1] input and fc input" % P_DROP,
        input="synthetic 224x224 street frame with pedestrian (data/synthetic_frame.png)",
        samples_requested=S, trials=TRIALS, eps=EPS_FULL, s_min=S_MIN, k=K,
        case1=dict(label="Case 1: PyTorch CPU naive", latency_ms_median=statistics.median(t1),
                   latency_ms_min=min(t1), latency_ms_max=max(t1), samples_executed=S,
                   per_pass_ms=statistics.median(t1) / S, cached_bytes=0, **r1),
        case2=dict(label="Case 2: PyTorch CPU IC + early exit", latency_ms_median=statistics.median(t2),
                   latency_ms_min=min(t2), latency_ms_max=max(t2), samples_executed=s2,
                   cached_bytes=int(cache.numel() * cache.element_size()), cached_shape=list(cache.shape), **r2),
        trunk_ms=trunk_ms, head_ms=head_ms, head_fraction_of_pass=head_ms / (trunk_ms + head_ms),
        per_pass_outputs_identical=identical, running_mean_class_variance=trace, variance_deltas=deltas,
        eps_sweep_estimated=sweep,
    )


# ----------------------------------------------------------------------------
# B. Matched tile workload (hardware arithmetic and masks)
# ----------------------------------------------------------------------------
def tile_workload(hw_eps=TILE_EPS):
    torch.set_grad_enabled(False)
    x = ref.read_hex_lines(os.path.join(DATA, "real_input_frame.hex"))
    w = ref.read_hex_lines(os.path.join(DATA, "real_layer_weights.hex")).reshape(4, 64, 64)
    wl = json.load(open(os.path.join(DATA, "benchmark_workload.json")))
    cfgs = [dict(scale=1, shift=L["shift"], bias=0, relu=L["relu"], pool=L["pool"]) for L in wl["layers"]]
    N, B = wl["schedule"]["N"], wl["schedule"]["B"]
    det = N - B
    # Hardware mask order: sample 1 -> Stage 4 at layers det..N-1; sample s>1 -> replay mask, then layers det+1..N-1
    ms = ref.MaskStream()
    masks = {}
    for s in range(1, S + 1):
        if s == 1:
            for l in range(det, N):
                masks[(1, l)] = ref.mask_vector(ms.next_word())
        else:
            masks[(s, det)] = ref.mask_vector(ms.next_word())
            for l in range(det + 1, N):
                masks[(s, l)] = ref.mask_vector(ms.next_word())

    xt = torch.tensor(x, dtype=torch.float32)
    wt = [torch.tensor(w[i], dtype=torch.float32).t().contiguous() for i in range(N)]
    mt = {k: torch.tensor(v, dtype=torch.float32) for k, v in masks.items()}

    def layer(h, i):
        c = cfgs[i]
        y = torch.floor(h @ wt[i] / (1 << c["shift"])).clamp(-128, 127)     # integer-exact in float32
        if c["relu"]:
            y = torch.relu(y)
        if c["pool"]:
            y = torch.floor(y.reshape(-1, 4, 64).sum(1) / 4)
        return y

    def reduce(finals):
        f = torch.stack(finals).to(torch.int64)
        s = f.shape[0]
        tot = f.sum(0)
        mean = torch.where(tot >= 0, tot // s, -((-tot) // s))
        var = (f * f).sum(0) // s - mean * mean
        return mean, var

    def case1():
        finals = []
        for s in range(1, S + 1):
            h = xt
            for l in range(1, N + 1):
                h = layer(h, l - 1)
                if det <= l < N:
                    h = h * mt[(s, l)]
            finals.append(h[0])
        return finals, reduce(finals)

    def case2():
        h = xt
        for l in range(1, det + 1):
            h = layer(h, l - 1)
        cache = h
        finals, prev, stable = [], None, 0
        for s in range(1, S + 1):
            h = cache * mt[(s, det)]
            for l in range(det + 1, N + 1):
                h = layer(h, l - 1)
                if l < N:
                    h = h * mt[(s, l)]
            finals.append(h[0])
            _, var = reduce(finals)
            delta = int((var - prev).abs().max()) if prev is not None else 0
            prev = var
            if s < S:
                stable = stable + 1 if (s > 1 and s >= ref.EE_MIN and delta <= hw_eps) else 0
                if stable >= ref.EE_K:
                    break
        return finals, reduce(finals)

    for _ in range(20):
        case1(), case2()
    t1, t2 = [], []
    for _ in range(TILE_REPS):
        t0 = time.perf_counter(); f1, (m1, v1) = case1(); t1.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); f2, (m2, v2) = case2(); t2.append((time.perf_counter() - t0) * 1e3)

    model_full = ref.run_inference(x, w, cfgs, N, B, S, 16)
    model_ee = ref.run_inference(x, w, cfgs, N, B, S, 8, umps=True, utag=True, ee=True, ee_eps=hw_eps)
    ok1 = [list(map(int, f)) for f in f1] == [list(map(int, f)) for f in model_full["finals"]] and \
        list(map(int, m1)) == list(map(int, model_full["mean"])) and list(map(int, v1)) == list(map(int, model_full["var"]))
    ok2 = len(f2) == model_ee["s_actual"] and list(map(int, m2)) == list(map(int, model_ee["mean"])) and \
        list(map(int, v2)) == list(map(int, model_ee["var"]))
    return dict(
        workload="ResNet-18 tile: 4x4x64 stem activations, 4 x 1x1 layers (layer1 centre taps), N=4, B=2",
        samples_requested=S, reps=TILE_REPS, eps=hw_eps,
        case1=dict(label="Case 1 (tile): PyTorch CPU naive", latency_ms_median=statistics.median(t1),
                   latency_ms_min=min(t1), samples_executed=S, layers_run=S * N,
                   bit_exact_vs_hardware_model=ok1),
        case2=dict(label="Case 2 (tile): PyTorch CPU IC + early exit", latency_ms_median=statistics.median(t2),
                   latency_ms_min=min(t2), samples_executed=len(f2), layers_run=det + len(f2) * B,
                   bit_exact_vs_hardware_model=ok2),
    )


def main():
    torch.set_num_threads(torch.get_num_threads())
    env = dict(cpu=cpu_name(), torch=torch.__version__, threads=torch.get_num_threads(),
               python=platform.python_version(), os=platform.platform())
    print("CPU: %s, torch %s, %d threads" % (env["cpu"], env["torch"], env["threads"]))
    fm = full_model()
    print("Full ResNet-18  Case 1: %.1f ms (%d passes)  Case 2: %.1f ms (%d passes), identical passes=%s, top-1 %s (%.3f)"
          % (fm["case1"]["latency_ms_median"], S, fm["case2"]["latency_ms_median"], fm["case2"]["samples_executed"],
             fm["per_pass_outputs_identical"], fm["case1"]["top1_label"], fm["case1"]["top1_prob"]))
    tw = tile_workload()
    print("Tile workload   Case 1: %.3f ms  Case 2: %.3f ms (%d samples), bit-exact %s / %s"
          % (tw["case1"]["latency_ms_median"], tw["case2"]["latency_ms_median"], tw["case2"]["samples_executed"],
             tw["case1"]["bit_exact_vs_hardware_model"], tw["case2"]["bit_exact_vs_hardware_model"]))
    with open(os.path.join(DATA, "software_benchmark.json"), "w") as fh:
        json.dump(dict(environment=env, full_model=fm, tile=tw), fh, indent=2)
    print("wrote data/software_benchmark.json")


if __name__ == "__main__":
    main()
