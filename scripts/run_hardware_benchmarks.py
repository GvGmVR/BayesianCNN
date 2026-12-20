"""
Cycle-accurate hardware benchmark on the DroNet workload (Case 3 and Case 4).

  Case 3  Paper baseline: UMPS = U-Tagging = early exit = 0, IC sized for the cached map
  Case 4  Full UAMH:      UMPS + U-Tagging + early exit, IC halved (forces spills)

Both cases run test_benches/tb_dronet_top.v on rtl/bcnn_top.v with Icarus Verilog, on the
DroNet network built by scripts/dronet_golden.py (mini 40x40 by default, --full for
200x200 in 10-row strips). The testbench checks every layer output and the final mean /
variance bit-exact against the golden model, so a case only counts if it passes. Its
"BM <key> <value>" lines give cycles, off-chip traffic and IC telemetry.

Off-chip traffic is counted in beats of PC bytes (16 bytes at PC = 16). The host still moves
every layer output through DRAM (no AXI master yet), so dram_in + egress is an upper bound.

Output: data/hardware_benchmark_dronet.json (the older ResNet-tile results in
        data/hardware_benchmark.json are left as they were)
Usage:  python scripts/run_hardware_benchmarks.py [--full] [--S 16]
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CLOCK_HZ = 220e6


def rtl_sources():
    files = []
    for d in ("stage1_buffers", "stage2_sampler", "stage3_pe_array", "stage4_functional", "UAMH",
              "stage5_cache_reduction"):
        files += sorted(glob.glob(os.path.join("rtl", d, "*.v")))
    files += ["rtl/layer_desc_table.v", "rtl/bcnn_top.v", "test_benches/tb_dronet_top.v"]
    return [f.replace("\\", "/") for f in files]


def read_cfg(path):
    cfg = {}
    for line in open(path):
        p = line.split()
        if len(p) >= 3 and p[0] == "`define":
            cfg[p[1]] = p[2]
    return cfg


def run_case(name, golden_args, plus, out_dir):
    subprocess.run([sys.executable, "scripts/dronet_golden.py", "--out", out_dir] + golden_args,
                   check=True, cwd=ROOT, capture_output=True, text=True)
    exe = os.path.join(out_dir, "bench.out")
    subprocess.run(["iverilog", "-I", "rtl", "-I", out_dir, "-g2005-sv", "-o", exe] + rtl_sources(),
                   check=True, cwd=ROOT, capture_output=True, text=True)
    t0 = time.time()
    r = subprocess.run(["vvp", "-n", exe, "+nodump"] + plus, cwd=ROOT, capture_output=True, text=True)
    bm = {}
    for line in r.stdout.splitlines():
        p = line.split()
        if len(p) == 3 and p[0] == "BM":
            bm[p[1]] = int(p[2])
    ok = ("PASSED PERFECTLY" in r.stdout) and ("[ERROR]" not in r.stdout)
    cfg = read_cfg(os.path.join(ROOT, out_dir, "tb_cfg.vh"))
    bm["ic_depth_lines"] = int(cfg["TB_IC_DEPTH"])
    bm["ic_depth_bytes"] = int(cfg["TB_IC_DEPTH"]) * int(cfg["TB_PF"])
    bm["samples_requested"] = int(cfg["TB_S"])
    bm["sim_seconds"] = round(time.time() - t0, 1)
    bm["bit_exact"] = ok
    bm["latency_us"] = round(bm.get("cycles", 0) / CLOCK_HZ * 1e6, 2)
    bm["offchip_beats"] = (bm.get("dram_in_beats", 0) + bm.get("egress_beats", 0) +
                           bm.get("spill_beats", 0) + bm.get("spill_return_beats", 0))
    return bm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="200x200 DroNet (about 10 minutes per case)")
    ap.add_argument("--S", type=int, default=16)
    ap.add_argument("--eps", type=int, default=300, help="early-exit tolerance for Case 4")
    a = ap.parse_args()
    os.chdir(ROOT)
    base = ["--preset", "full", "--strip-rows", "10"] if a.full else ["--preset", "mini"]
    base += ["--S", str(a.S)]
    tag = "full" if a.full else "mini"

    # IC needed by the cached layer, to halve it for Case 4
    probe = "sim/bench_%s_probe" % tag
    subprocess.run([sys.executable, "scripts/dronet_golden.py", "--out", probe] + base,
                   check=True, capture_output=True, text=True)
    ic_full = int(read_cfg(os.path.join(probe, "tb_cfg.vh"))["TB_IC_DEPTH"])

    cases = {
        "case3": dict(label="Case 3: Paper baseline HW", golden=base, plus=[]),
        "case4": dict(label="Case 4: Full UAMH HW", golden=base + ["--ic-depth", str(ic_full // 2)],
                      plus=["+umps", "+utag", "+early_exit", "+ee_eps=%d" % a.eps]),
    }
    out = dict(workload="DroNet %s, PC=PF=16, B=1, S=%d" % (tag, a.S), clock_hz=CLOCK_HZ,
               beat_bytes=16, cases={})
    for name, c in cases.items():
        print("running", c["label"], "...", flush=True)
        m = run_case(name, c["golden"], c["plus"], "sim/bench_%s_%s" % (tag, name))
        m["label"] = c["label"]
        out["cases"][name] = m
        print("  bit-exact=%s cycles=%d (%.1f us) samples=%d/%d offchip=%d beats IC %d/%d bytes spilled=%d"
              % (m["bit_exact"], m["cycles"], m["latency_us"], m["samples"], m["samples_requested"],
                 m["offchip_beats"], m["ic_bytes"], m["ic_depth_bytes"], m["spill_beats"]))
    c3, c4 = out["cases"]["case3"], out["cases"]["case4"]
    out["case4_vs_case3"] = dict(
        speedup=round(c3["cycles"] / max(1, c4["cycles"]), 3),
        ic_bytes_ratio=round(c4["ic_depth_bytes"] / max(1, c3["ic_depth_bytes"]), 3),
        offchip_ratio=round(c4["offchip_beats"] / max(1, c3["offchip_beats"]), 3))
    path = os.path.join(DATA, "hardware_benchmark_dronet.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote data/hardware_benchmark_dronet.json")
    return 0 if (c3["bit_exact"] and c4["bit_exact"]) else 1


if __name__ == "__main__":
    sys.exit(main())
