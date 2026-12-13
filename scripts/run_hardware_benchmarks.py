"""
Step 3 of the benchmarking suite: cycle-accurate hardware runs (Case 3 and Case 4).

  Case 3  Paper baseline: umps = utag = early exit = 0, IC sized for the cached map (16 lines, 1 KiB)
  Case 4  Full UAMH:      UMPS + U-Tagging + early exit, IC halved (8 lines, 512 B)

Both cases run test_benches/tb_benchmark.v on rtl/bcnn_top.v with Icarus Verilog (in parallel),
on the ResNet-18 tile workload exported by export_resnet_hex.py. Every reported number is
cross-checked against the bit-exact reference model (scripts/bcnn_ref_model.py): per-sample
outputs, mean, variance, samples executed, IC telemetry and off-chip traffic. The model is then
used for an early-exit threshold sweep. Temporary simulation binaries are deleted afterwards.

Output: data/hardware_benchmark.json
Usage:  venv/Scripts/python.exe scripts/run_hardware_benchmarks.py
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bcnn_ref_model as ref  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CLOCK_HZ = 220e6
BEAT_BYTES = 64

CASES = {
    "case3": dict(label="Case 3: Paper baseline HW", ic_depth=16, ic_aw=4, umps=False, utag=False, ee=False,
                  eps=ref.EE_EPS, smin=ref.EE_MIN),
    "case4": dict(label="Case 4: Full UAMH HW", ic_depth=8, ic_aw=3, umps=True, utag=True, ee=True,
                  eps=40, smin=ref.EE_MIN),
}


def rtl_sources():
    files = []
    for d in ("stage1_buffers", "stage2_sampler", "stage3_pe_array", "stage4_functional", "UAMH", "stage5_cache_reduction"):
        files += sorted(glob.glob(os.path.join(ROOT, "rtl", d, "*.v")))
    return files + [os.path.join(ROOT, "rtl", "bcnn_top.v"), os.path.join(ROOT, "test_benches", "tb_benchmark.v")]


def compile_case(tmp, name, c):
    out = os.path.join(tmp, name + ".vvp")
    cmd = ["iverilog", "-g2005-sv", "-I", os.path.join(ROOT, "rtl"), "-I", DATA,
           "-Ptb_benchmark.IC_DEPTH=%d" % c["ic_depth"], "-Ptb_benchmark.IC_AW=%d" % c["ic_aw"],
           "-o", out] + rtl_sources()
    subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True, text=True)
    return out


def plusargs(c):
    args = ["+nodump", "+eps=%d" % c["eps"], "+smin=%d" % c["smin"]]
    for key in ("umps", "utag", "ee"):
        if c[key]:
            args.append("+" + key)
    return args


def parse(stdout):
    res = dict(finals={}, mean=None, var=None)
    for ln in stdout.splitlines():
        p = ln.split()
        if not p:
            continue
        if p[0] == "BM" and len(p) == 3 and p[1] not in ("error",):
            res[p[1]] = int(p[2])
        elif p[0] == "BM_FINAL":
            res["finals"][int(p[1])] = [int(v) for v in p[2:]]
        elif p[0] == "BM_MEAN":
            res["mean"] = [int(v) for v in p[1:]]
        elif p[0] == "BM_VAR":
            res["var"] = [int(v) for v in p[1:]]
        elif p[0] == "BM" and p[1] == "error":
            raise RuntimeError("simulation error: " + ln)
    return res


def load_workload():
    x = ref.read_hex_lines(os.path.join(DATA, "real_input_frame.hex"))
    w = ref.read_hex_lines(os.path.join(DATA, "real_layer_weights.hex")).reshape(4, 64, 64)
    wl = json.load(open(os.path.join(DATA, "benchmark_workload.json")))
    cfgs = [dict(scale=1, shift=L["shift"], bias=0, relu=L["relu"], pool=L["pool"]) for L in wl["layers"]]
    return x, w, cfgs, wl


def verify(hw, model):
    """Compare hardware telemetry with the reference model; return list of mismatches."""
    errs = []
    s = model["s_actual"]
    for i in range(1, s + 1):
        if hw["finals"].get(i) != [int(v) for v in model["finals"][i - 1]]:
            errs.append("sample %d output" % i)
    if hw["mean"] != [int(v) for v in model["mean"]]:
        errs.append("mean")
    if hw["var"] != [int(v) for v in model["var"]]:
        errs.append("variance")
    checks = dict(samples_executed=s, early_exit_triggered=int(model["early_exit"]), layers_run=model["layers_run"],
                  ic_lines=model["ic_lines"], ic_bytes=model["ic_bytes"], high_u_cached=model["high_u_cached"],
                  low_u_bypassed=model["low_u_bypassed"], **model["traffic"])
    for k, v in checks.items():
        if hw.get(k) != v:
            errs.append("%s: hw %s model %s" % (k, hw.get(k), v))
    return errs


def main():
    x, w, cfgs, wl = load_workload()
    N, B, S = wl["schedule"]["N"], wl["schedule"]["B"], wl["schedule"]["S"]
    tmp = tempfile.mkdtemp(prefix="bcnn_bench_")
    results = {}
    try:
        procs = {}
        for name, c in CASES.items():
            binary = compile_case(tmp, name, c)
            print("compiled %s (IC %d lines)" % (name, c["ic_depth"]))
            procs[name] = (subprocess.Popen(["vvp", binary] + plusargs(c), cwd=ROOT, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True), time.perf_counter())
        for name, (proc, t0) in procs.items():
            out, _ = proc.communicate()
            wall = time.perf_counter() - t0
            if proc.returncode != 0 or "BM done" not in out:
                raise RuntimeError("%s failed:\n%s" % (name, out[-2000:]))
            hw = parse(out)
            c = CASES[name]
            model = ref.run_inference(x, w, cfgs, N, B, S, c["ic_depth"], umps=c["umps"], utag=c["utag"],
                                      ee=c["ee"], ee_eps=c["eps"], ee_min=c["smin"])
            errs = verify(hw, model)
            traffic = {k: hw[k] for k in ("dram_in_beats", "weight_beats", "egress_beats", "spill_write_beats",
                                          "spill_read_beats")}
            total_beats = sum(traffic.values())
            finals = [hw["finals"][i] for i in sorted(hw["finals"])]
            running_var = []
            for i in range(1, len(finals) + 1):
                _, v = ref.running_stats(finals[:i])
                running_var.append(float(np.mean(v)))
            results[name] = dict(
                label=c["label"], config=dict(umps=c["umps"], utag=c["utag"], early_exit=c["ee"], eps=c["eps"],
                                              s_min=c["smin"], ic_depth_lines=c["ic_depth"],
                                              ic_capacity_bytes=hw["ic_capacity_bytes"]),
                cycles=hw["cycles"], latency_ms=hw["cycles"] / CLOCK_HZ * 1e3,
                samples_executed=hw["samples_executed"], samples_requested=S,
                early_exit_triggered=bool(hw["early_exit_triggered"]), layers_run=hw["layers_run"],
                traffic_beats=traffic, total_offchip_beats=total_beats, total_offchip_bytes=total_beats * BEAT_BYTES,
                ic_lines=hw["ic_lines"], ic_bytes_used=hw["ic_bytes"],
                ic_compression=hw["ic_lines"] * 64 / hw["ic_bytes"] if hw["ic_bytes"] else None,
                high_u_cached=hw["high_u_cached"], low_u_bypassed=hw["low_u_bypassed"], spilled_lines=hw["spill_write_beats"],
                mean=hw["mean"], variance=hw["var"], mean_variance=float(np.mean(hw["var"])),
                per_sample_outputs=finals, running_mean_variance=running_var, model_deltas=model["deltas"],
                verified_against_reference_model=not errs, mismatches=errs, simulation_wall_s=round(wall, 1))
            print("%s: %d cycles (%.4f ms @ 220 MHz), %d/%d samples, %d off-chip beats, IC %d lines in %d B, "
                  "verified=%s %s" % (name, hw["cycles"], results[name]["latency_ms"], hw["samples_executed"], S,
                                      total_beats, hw["ic_lines"], hw["ic_bytes"], not errs, errs or ""))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # Early-exit threshold sweep (reference model, verified bit-exact against the RTL above)
    sweep = []
    for eps in (4, 10, 20, 40, 80, 160):
        m = ref.run_inference(x, w, cfgs, N, B, S, 8, umps=True, utag=True, ee=True, ee_eps=eps)
        sweep.append(dict(eps=eps, samples_executed=m["s_actual"], layers_run=m["layers_run"],
                          total_offchip_beats=int(m["traffic"]["dram_in_beats"] + m["traffic"]["weight_words"] * 64 +
                                                  m["traffic"]["egress_beats"] + m["traffic"]["spill_write_beats"] +
                                                  m["traffic"]["spill_read_beats"]),
                          mean_abs_error_vs_full_S=float(np.mean(np.abs(m["mean"] - results["case3"]["mean"])))))

    out = dict(
        workload=wl, clock_mhz=CLOCK_HZ / 1e6, beat_bytes=BEAT_BYTES,
        dram_model="ideal host / DRAM in tb_benchmark.v: one 512-bit beat per cycle, zero latency",
        cases=results, early_exit_sweep_model=sweep,
        tool=subprocess.run(["iverilog", "-V"], capture_output=True, text=True).stdout.splitlines()[0],
    )
    with open(os.path.join(DATA, "hardware_benchmark.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote data/hardware_benchmark.json")


if __name__ == "__main__":
    main()
