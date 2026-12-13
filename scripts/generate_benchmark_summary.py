"""
Step 4 of the benchmarking suite: aggregate Cases 1-4, compute comparisons, plot, report.

Inputs:  data/software_benchmark.json, data/hardware_benchmark.json
Outputs: images/benchmark_latency_comparison.png
         images/benchmark_dram_traffic.png
         images/benchmark_variance_convergence.png
         data/benchmark_report.md

Speedups between CPU and hardware are only computed on the matched tile workload (the same
network, data, arithmetic and dropout masks on both); the full ResNet-18 results are CPU-only.

Usage:  venv/Scripts/python.exe scripts/generate_benchmark_summary.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
IMAGES = os.path.join(ROOT, "images")

BLUE, AMBER, VIOLET, GREY, GREEN = "#1A73E8", "#F29900", "#9334E6", "#5F6368", "#188038"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 13.5, "axes.labelsize": 12.5,
                     "axes.edgecolor": "#5F6368", "axes.grid": True, "grid.color": "#E0E0E0", "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "legend.frameon": False})


def fmt_ms(v):
    return "%.4f" % v if v < 0.1 else ("%.3f" % v if v < 10 else "%.1f" % v)


def main():
    sw = json.load(open(os.path.join(DATA, "software_benchmark.json")))
    hw = json.load(open(os.path.join(DATA, "hardware_benchmark.json")))
    fm, tile = sw["full_model"], sw["tile"]
    c3, c4 = hw["cases"]["case3"], hw["cases"]["case4"]
    S = c3["samples_requested"]
    os.makedirs(IMAGES, exist_ok=True)

    lat = {"Case 1\nCPU naive": tile["case1"]["latency_ms_median"],
           "Case 2\nCPU IC + early exit": tile["case2"]["latency_ms_median"],
           "Case 3\nHW baseline": c3["latency_ms"],
           "Case 4\nHW full UAMH": c4["latency_ms"]}
    sp = dict(hw3_vs_cpu1=lat["Case 1\nCPU naive"] / c3["latency_ms"],
              hw4_vs_cpu1=lat["Case 1\nCPU naive"] / c4["latency_ms"],
              hw4_vs_cpu2=lat["Case 2\nCPU IC + early exit"] / c4["latency_ms"],
              hw4_vs_hw3=c3["latency_ms"] / c4["latency_ms"],
              cpu2_vs_cpu1=lat["Case 1\nCPU naive"] / lat["Case 2\nCPU IC + early exit"],
              full_cpu2_vs_cpu1=fm["case1"]["latency_ms_median"] / fm["case2"]["latency_ms_median"])
    dram_red = (1 - c4["total_offchip_beats"] / c3["total_offchip_beats"]) * 100
    sample_save = (1 - c4["samples_executed"] / S) * 100
    mean_err = float(np.mean(np.abs(np.array(c4["mean"]) - np.array(c3["mean"]))))
    var_err = float(np.mean(np.abs(np.array(c4["variance"]) - np.array(c3["variance"]))))
    top3 = int(np.argmax(c3["mean"])), int(np.argmax(c4["mean"]))

    # ---------------- Figure 1: latency ----------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw=dict(width_ratios=[2.1, 1]))
    ax = axes[0]
    names = list(lat)
    vals = [lat[n] for n in names]
    bars = ax.bar(names, vals, color=[GREY, "#9AA0A6", BLUE, AMBER], edgecolor="#3C4043", linewidth=0.8, width=0.62)
    ax.set_yscale("log")
    ax.set_ylabel("Latency per Bayesian inference (ms, log scale)")
    ax.set_title("(a) Matched ResNet-18 tile workload, S = %d" % S)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, fmt_ms(v) + " ms", ha="center", va="bottom", fontsize=11.5)
    ax.set_ylim(min(vals) / 4, max(vals) * 8)
    ax.text(0.99, 0.97, "HW at 220 MHz (cycle-accurate RTL simulation)\nCPU: %s, PyTorch %s"
            % (sw["environment"]["cpu"], sw["environment"]["torch"]), transform=ax.transAxes, ha="right", va="top",
            fontsize=10, color=GREY)
    ax = axes[1]
    fv = [fm["case1"]["latency_ms_median"], fm["case2"]["latency_ms_median"]]
    bars = ax.bar(["Case 1\nCPU naive", "Case 2\nCPU IC + early exit"], fv, color=[GREY, "#9AA0A6"],
                  edgecolor="#3C4043", linewidth=0.8, width=0.55)
    ax.set_ylabel("Latency per Bayesian inference (ms)")
    ax.set_title("(b) Full Bayesian ResNet-18, 224×224, CPU only")
    for b, v, s in zip(bars, fv, [fm["case1"]["samples_executed"], fm["case2"]["samples_executed"]]):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.02, "%.1f ms\n(%d passes)" % (v, s), ha="center", va="bottom",
                fontsize=11.5)
    ax.set_ylim(0, max(fv) * 1.25)
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES, "benchmark_latency_comparison.png"), dpi=200)
    plt.close(fig)

    # ---------------- Figure 2: off-chip traffic ----------------
    comps = [("dram_in_beats", "Layer input (DRAM → chip)", BLUE), ("weight_beats", "Weights (4 KiB / layer)", GREY),
             ("egress_beats", "Layer egress (chip → DRAM)", AMBER), ("spill_write_beats", "IC spill write", VIOLET),
             ("spill_read_beats", "IC spill read-back", GREEN)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    labels = ["Case 3\nHW baseline", "Case 4\nHW full UAMH"]
    bottom = np.zeros(2)
    for key, name, col in comps:
        v = np.array([c3["traffic_beats"][key], c4["traffic_beats"][key]], dtype=float)
        ax.bar(labels, v, bottom=bottom, color=col, edgecolor="white", linewidth=0.8, width=0.5, label=name)
        bottom += v
    for i, tot in enumerate(bottom):
        ax.text(i, tot * 1.01, "%d beats\n(%.1f KiB)" % (tot, tot * 64 / 1024), ha="center", va="bottom", fontsize=11.5)
    ax.set_ylim(0, bottom.max() * 1.2)
    ax.set_ylabel("Off-chip traffic (512-bit beats)")
    ax.set_title("(a) Total off-chip traffic per inference")
    ax.legend(loc="upper right", fontsize=10.5)
    ax = axes[1]
    small = [c for c in comps if c[0] != "weight_beats"]
    xpos = np.arange(len(small))
    ax.bar(xpos - 0.2, [c3["traffic_beats"][k] for k, _, _ in small], 0.4, color=BLUE, label="Case 3")
    ax.bar(xpos + 0.2, [c4["traffic_beats"][k] for k, _, _ in small], 0.4, color=AMBER, label="Case 4")
    ax.set_xticks(xpos, [n.replace(" (", "\n(") for _, n, _ in small], fontsize=10)
    ax.set_ylabel("512-bit beats")
    ax.set_title("(b) Feature-map traffic (excluding weights)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES, "benchmark_dram_traffic.png"), dpi=200)
    plt.close(fig)

    # ---------------- Figure 3: variance convergence ----------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8))
    ax = axes[0]
    s_axis = np.arange(1, S + 1)
    ax.plot(s_axis, fm["running_mean_class_variance"], "-o", color=GREY, ms=4.5, label="Case 1 (all %d passes)" % S)
    se = fm["case2"]["samples_executed"]
    ax.plot(s_axis[:se], fm["running_mean_class_variance"][:se], "--o", color=BLUE, ms=3.5, lw=1.6,
            label=("Case 2 (exit at s = %d)" % se) if se < S else
            "Case 2 (no exit at this ε; identical passes)")
    ax.axvline(se, color=BLUE, ls="--", lw=1.2)
    ax.set_xlabel("Monte Carlo sample s")
    ax.set_ylabel("Running variance of softmax output (mean over classes)")
    ax.set_title("(a) Full Bayesian ResNet-18 on CPU (ε = %g)" % fm["eps"])
    ax.legend(loc="lower right")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax = axes[1]
    ax.plot(s_axis, c3["running_mean_variance"], "-o", color=BLUE, ms=4.5, label="Case 3 HW (all %d samples)" % S)
    s4 = c4["samples_executed"]
    ax.plot(s_axis[:s4], c4["running_mean_variance"], "-o", color=AMBER, ms=5.5, lw=2.2,
            label="Case 4 HW (early exit at s = %d)" % s4)
    ax.axvline(s4, color=AMBER, ls="--", lw=1.2)
    ax2 = ax.twinx()
    ax2.plot(s_axis[1:], c3["model_deltas"][1:], ":", color=VIOLET, lw=1.6, label="max |Δσ²| per pass")
    ax2.axhline(c4["config"]["eps"], color=VIOLET, lw=1.0, ls="-.", label="ε = %d" % c4["config"]["eps"])
    ax2.set_ylabel("max per-channel variance change", color=VIOLET)
    ax2.grid(False)
    ax.set_xlabel("Monte Carlo sample s")
    ax.set_ylabel("Running variance (INT8 units², mean over 64 channels)")
    ax.set_title("(b) Accelerator, ResNet-18 tile (S_min = %d, K = 2)" % c4["config"]["s_min"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=10.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(os.path.join(IMAGES, "benchmark_variance_convergence.png"), dpi=200)
    plt.close(fig)

    # ---------------- Markdown report ----------------
    env = sw["environment"]
    wl = hw["workload"]
    L = []
    L.append("# BayesCNN Accelerator — Benchmark Report\n")
    L.append("Generated by `scripts/generate_benchmark_summary.py` from `data/software_benchmark.json` and "
             "`data/hardware_benchmark.json`.\n")
    L.append("## 1. Setup\n")
    L.append("| Item | Value |\n|---|---|")
    L.append("| CPU (Cases 1–2) | %s, %d PyTorch threads, PyTorch %s, Python %s |" % (env["cpu"], env["threads"], env["torch"], env["python"]))
    L.append("| Hardware (Cases 3–4) | `rtl/bcnn_top.v`, cycle-accurate simulation (%s), latency = cycles / 220 MHz |" % hw["tool"])
    L.append("| Off-chip memory model | %s |" % hw["dram_model"])
    L.append("| Model | %s |" % wl["model"])
    L.append("| Input | %s |" % wl["input"])
    L.append("| Tile workload | %s rows %d–%d, cols %d–%d of the stem output; INT8 scale %.4f |"
             % (wl["tile"]["source"], wl["tile"]["row"], wl["tile"]["row"] + 3, wl["tile"]["col"], wl["tile"]["col"] + 3,
                wl["tile"]["activation_scale"]))
    L.append("| Tile layers | " + "; ".join("L%d %s (shift %d%s)" % (i + 1, l["source"], l["shift"],
                                                                    ", avg-pool" if l["pool"] else "")
                                           for i, l in enumerate(wl["layers"])) + " |")
    L.append("| Schedule | N = %d, B = %d, S = %d, %s |" % (wl["schedule"]["N"], wl["schedule"]["B"], wl["schedule"]["S"],
                                                            wl["schedule"]["mcd"]))
    L.append("")
    L.append("**Why a tile.** The accelerator RTL supports 1×1 convolutions without zero padding, at most PF = 64 "
             "filters per layer and 1,024 pixels per layer in Stage 1, and it simulates at roughly 0.3 s per clock. "
             "A full 224×224 ResNet-18 therefore cannot run on it. The hardware cases run a ResNet-18-derived tile: "
             "real stem activations and real (BatchNorm-folded, INT8) `layer1` weights, using the 3×3 centre taps as "
             "1×1 kernels. Cases 1 and 2 are measured twice: on this exact tile workload in PyTorch (for like-for-like "
             "speedups) and on the full Bayesian ResNet-18 (CPU-only results).\n")

    nox = next(r for r in hw["early_exit_sweep_model"] if r["eps"] == 4)
    fm_exit = [r for r in fm["eps_sweep_estimated"] if r["samples_executed"] < S and r["top1_matches_full_S"]]
    L.append("## Key findings\n")
    L.append("1. **Hardware vs CPU (same tile workload, same masks, bit-identical results):** the baseline accelerator "
             "(Case 3) is %.0f× faster than naive PyTorch (Case 1); full UAMH (Case 4) is %.0f× faster than Case 1 and "
             "%.0f× faster than PyTorch running the same IC + early-exit algorithm (Case 2). The CPU side of this "
             "comparison is dominated by PyTorch per-call overhead on 64-channel tensors."
             % (sp["hw3_vs_cpu1"], sp["hw4_vs_cpu1"], sp["hw4_vs_cpu2"]))
    L.append("2. **UAMH vs paper baseline in hardware:** %.2f× lower latency (%d → %d cycles) and %.1f %% less off-chip "
             "traffic, with half the IC BRAM. Almost all of it comes from early exit stopping after %d of %d samples: "
             "weights (4 KiB per layer execution) are %.0f %% of the baseline traffic."
             % (sp["hw4_vs_hw3"], c3["cycles"], c4["cycles"], dram_red, c4["samples_executed"], S,
                100 * c3["traffic_beats"]["weight_beats"] / c3["total_offchip_beats"]))
    L.append("3. **UMPS + U-Tagging without early exit cost traffic here:** at the package default ε = 4 no exit happens, "
             "and the halved IC spills %d lines that are re-read on every replay, giving %d beats vs %d for the baseline "
             "(+%.1f %%). Their benefit on this workload is the 50 %% smaller IC (%.2f× UMPS compression), not bandwidth."
             % (c4["spilled_lines"], nox["total_offchip_beats"], c3["total_offchip_beats"],
                100 * (nox["total_offchip_beats"] / c3["total_offchip_beats"] - 1), c4["ic_compression"]))
    L.append("4. **Early exit depends on ε:** with the hardware rule, ε = 4–20 never exits on this tile; ε = 40 stops at "
             "sample %d and changes the mean by %.2f INT8 units on average (same arg-max channel)."
             % (c4["samples_executed"], mean_err))
    L.append("5. **Full Bayesian ResNet-18 on the CPU:** intermediate caching alone gives %.2f× (%.0f → %.0f ms for %d "
             "passes). Early exit at the pre-set ε = %g did not trigger, because this frame's prediction is very uncertain "
             "(top-1 p = %.2f, mutual information %.2f nats); %s"
             % (sp["full_cpu2_vs_cpu1"], fm["case1"]["latency_ms_median"], fm["case2"]["latency_ms_median"], S, fm["eps"],
                fm["case1"]["top1_prob"], fm["case1"]["mutual_information"],
                ("the loosest threshold that still keeps the top-1 class is ε = %g (%d passes, about %.0f ms)."
                 % (fm_exit[0]["eps"], fm_exit[0]["samples_executed"], fm_exit[0]["est_latency_ms"])
                 if fm_exit else "no threshold in the sweep exits early without changing the top-1 class.")))
    L.append("")
    L.append("## 2. Matched workload: four-case comparison (ResNet-18 tile)\n")
    L.append("| Metric | Case 1: CPU naive | Case 2: CPU IC + early exit | Case 3: HW baseline | Case 4: HW full UAMH |")
    L.append("|---|---|---|---|---|")
    L.append("| Latency per inference (ms) | %s | %s | %s | %s |" % tuple(fmt_ms(v) for v in lat.values()))
    L.append("| Clock cycles | — | — | %d | %d |" % (c3["cycles"], c4["cycles"]))
    L.append("| MC samples executed / requested | %d / %d | %d / %d | %d / %d | %d / %d |"
             % (tile["case1"]["samples_executed"], S, tile["case2"]["samples_executed"], S, c3["samples_executed"], S,
                c4["samples_executed"], S))
    L.append("| Layer executions | %d | %d | %d | %d |" % (tile["case1"]["layers_run"], tile["case2"]["layers_run"],
                                                          c3["layers_run"], c4["layers_run"]))
    L.append("| Off-chip traffic (512-bit beats) | — | — | %d (%.1f KiB) | %d (%.1f KiB) |"
             % (c3["total_offchip_beats"], c3["total_offchip_bytes"] / 1024, c4["total_offchip_beats"], c4["total_offchip_bytes"] / 1024))
    L.append("| IC provisioned / used (bytes) | — | — | %d / %d | %d / %d |"
             % (c3["config"]["ic_capacity_bytes"], c3["ic_bytes_used"], c4["config"]["ic_capacity_bytes"], c4["ic_bytes_used"]))
    L.append("| IC lines cached / spilled | — | — | %d / %d | %d / %d |" % (c3["ic_lines"], c3["spilled_lines"], c4["ic_lines"], c4["spilled_lines"]))
    L.append("| UMPS compression (lines × 64 / bytes) | — | — | %.2f× | %.2f× |" % (c3["ic_compression"], c4["ic_compression"]))
    L.append("| Output check | bit-exact vs HW model: %s | bit-exact vs HW model: %s | bit-exact vs model: %s | bit-exact vs model: %s |"
             % (tile["case1"]["bit_exact_vs_hardware_model"], tile["case2"]["bit_exact_vs_hardware_model"],
                c3["verified_against_reference_model"], c4["verified_against_reference_model"]))
    L.append("")
    L.append("### Derived comparisons\n")
    L.append("| Comparison | Result |\n|---|---|")
    L.append("| HW baseline vs CPU naive (Case 1 / Case 3 latency) | **%.0f×** faster |" % sp["hw3_vs_cpu1"])
    L.append("| HW full UAMH vs CPU naive (Case 1 / Case 4) | **%.0f×** faster |" % sp["hw4_vs_cpu1"])
    L.append("| HW full UAMH vs CPU with the same algorithm (Case 2 / Case 4) | **%.0f×** faster |" % sp["hw4_vs_cpu2"])
    L.append("| UAMH vs paper baseline in hardware (Case 3 / Case 4) | **%.2f×** faster |" % sp["hw4_vs_hw3"])
    L.append("| IC + early exit in software (Case 1 / Case 2, tile) | %.2f× faster |" % sp["cpu2_vs_cpu1"])
    L.append("| Off-chip traffic change, Case 4 vs Case 3 | %s%.1f %% (%d → %d beats) |"
             % ("−" if dram_red >= 0 else "+", abs(dram_red), c3["total_offchip_beats"], c4["total_offchip_beats"]))
    L.append("| IC storage: UMPS compression | %.2f× (%d lines in %d B instead of %d B) |"
             % (c4["ic_compression"], c4["ic_lines"], c4["ic_bytes_used"], c4["ic_lines"] * 64))
    L.append("| IC provisioning | Case 4 runs correctly with %d B of IC versus %d B for Case 3 (%.0f %% less BRAM); %d lines spilled and replayed |"
             % (c4["config"]["ic_capacity_bytes"], c3["config"]["ic_capacity_bytes"],
                (1 - c4["config"]["ic_capacity_bytes"] / c3["config"]["ic_capacity_bytes"]) * 100, c4["spilled_lines"]))
    L.append("| Monte Carlo samples skipped by early exit | %.0f %% (%d of %d run) |" % (sample_save, c4["samples_executed"], S))
    L.append("| Effect of early exit on the prediction | mean abs. Δ of the mean = %.2f, of the variance = %.1f (INT8 units, vs full S); arg-max channel %d → %d |"
             % (mean_err, var_err, top3[0], top3[1]))
    L.append("")
    L.append("### Off-chip traffic breakdown (512-bit beats)\n")
    L.append("| Component | Case 3 | Case 4 |\n|---|---|---|")
    for key, name, _ in comps:
        L.append("| %s | %d | %d |" % (name, c3["traffic_beats"][key], c4["traffic_beats"][key]))
    L.append("| **Total** | **%d** | **%d** |" % (c3["total_offchip_beats"], c4["total_offchip_beats"]))
    L.append("")
    L.append("### Early-exit threshold sensitivity (hardware rule, reference model verified against the RTL)\n")
    L.append("| ε | Samples run | Layer executions | Off-chip beats | Mean abs. Δ of the mean vs full S |\n|---|---|---|---|---|")
    for r in hw["early_exit_sweep_model"]:
        L.append("| %d%s | %d / %d | %d | %d | %.2f |" % (r["eps"], " (package default)" if r["eps"] == 4 else
                                                      (" (Case 4)" if r["eps"] == c4["config"]["eps"] else ""),
                                                      r["samples_executed"], S, r["layers_run"], r["total_offchip_beats"],
                                                      r["mean_abs_error_vs_full_S"]))
    L.append("")

    L.append("## 3. Full Bayesian ResNet-18 on the CPU (Cases 1 and 2)\n")
    L.append("| Metric | Case 1: naive | Case 2: IC + early exit |\n|---|---|---|")
    for key, name, f in [("latency_ms_median", "Latency, median of %d trials (ms)" % fm["trials"], "%.1f"),
                         ("samples_executed", "MC passes executed", "%d"), ("top1_label", "Top-1 class", "%s"),
                         ("top1_prob", "Top-1 predictive probability", "%.3f"),
                         ("predictive_entropy", "Predictive entropy (nats)", "%.3f"),
                         ("mutual_information", "Mutual information (nats)", "%.4f"),
                         ("mean_class_variance", "Mean per-class variance", "%.2e"),
                         ("cached_bytes", "Cached activation (bytes)", "%d")]:
        L.append("| %s | %s | %s |" % (name, f % fm["case1"][key], f % fm["case2"][key]))
    L.append("")
    L.append("- Speedup of Case 2 over Case 1: **%.2f×**. One pass splits into trunk %.1f ms (conv1 … layer4[0], cached in Case 2) "
             "and Bayesian head %.1f ms (layer4[1] + fc, replayed), so caching alone bounds the speedup at about "
             "(trunk + head) / head = %.1f× for large S." % (sp["full_cpu2_vs_cpu1"], fm["trunk_ms"], fm["head_ms"],
                                                            (fm["trunk_ms"] + fm["head_ms"]) / fm["head_ms"]))
    L.append("- Per-pass outputs of Case 2 are identical to Case 1 (same dropout seeds): %s. Early exit (ε = %g, S_min = %d, K = %d) "
             "stopped after %d of %d passes."
             % (fm["per_pass_outputs_identical"], fm["eps"], fm["s_min"], fm["k"], fm["case2"]["samples_executed"], S))
    L.append("- The ImageNet classifier labels a synthetic frame, so the class itself is not meaningful; the metrics show "
             "how the MC statistics evolve. ResNet-18 was not trained with dropout, so its MC-dropout uncertainty is uncalibrated.\n")
    L.append("| ε | Passes | Estimated latency (ms) | Top-1 unchanged vs S = %d |\n|---|---|---|---|" % S)
    for r in fm["eps_sweep_estimated"]:
        L.append("| %g | %d | %.1f | %s |" % (r["eps"], r["samples_executed"], r["est_latency_ms"], r["top1_matches_full_S"]))
    L.append("")
    L.append("## 4. Figures\n")
    L.append("![Latency](../images/benchmark_latency_comparison.png)\n")
    L.append("![Off-chip traffic](../images/benchmark_dram_traffic.png)\n")
    L.append("![Variance convergence](../images/benchmark_variance_convergence.png)\n")
    L.append("## 5. Caveats\n")
    L.append("- Hardware latency is the cycle count of the RTL at 220 MHz with an ideal DRAM model (one beat per cycle, no latency, "
             "weights pushed between layers). It excludes host-side transfer time and is a lower bound for a board.")
    L.append("- The hardware workload is a 4×4 tile with 1×1 layers; full-network hardware latency is not measured. "
             "CPU-vs-HW speedups are therefore stated only for the tile, where the CPU timing is dominated by PyTorch per-call "
             "overhead on very small tensors.")
    L.append("- Dropout rates differ: the hardware keeps each filter with p = 0.5 (N_LFSR = 1); the full software model uses "
             "p = 0.25 dropout.")
    L.append("- U-Tagging admits lines while there is room; with this workload every cached line is tagged HIGH, so the "
             "lines that do not fit in the halved IC are spilled to DRAM and read back on every replay. That read-back is "
             "the extra traffic UAMH trades for a 50 % smaller IC.")
    with open(os.path.join(DATA, "benchmark_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    print("Four-case summary (ResNet-18 tile, S = %d):" % S)
    for n, v in lat.items():
        print("  %-28s %10s ms" % (n.replace("\n", " "), fmt_ms(v)))
    print("  HW3 vs CPU1 %.0fx | HW4 vs CPU1 %.0fx | HW4 vs CPU2 %.0fx | HW4 vs HW3 %.2fx" %
          (sp["hw3_vs_cpu1"], sp["hw4_vs_cpu1"], sp["hw4_vs_cpu2"], sp["hw4_vs_hw3"]))
    print("  off-chip traffic %+.1f %% | UMPS %.2fx | samples skipped %.0f %%" % (-dram_red, c4["ic_compression"], sample_save))
    print("wrote images/benchmark_*.png and data/benchmark_report.md")


if __name__ == "__main__":
    main()
