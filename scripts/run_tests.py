#!/usr/bin/env python3
"""Regression runner for the BCNN accelerator testbenches (Icarus Verilog).

Run from the repository root:
    python scripts/run_tests.py            # every test except the slow ones
    python scripts/run_tests.py --all      # also the 200x200 DroNet run (about 10 minutes)
    python scripts/run_tests.py stage2 top # only the named tests
    python scripts/run_tests.py --list     # show the test names

Each test is compiled with  iverilog -I rtl -I data -g2005-sv  into sim/regress/
and run with vvp. A test passes when its log contains no "[ERROR]" line and
ends with a PASS banner. Logs stay in sim/regress/<name>.log.
"""
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join("sim", "regress")


def g(*patterns):
    files = []
    for p in patterns:
        hits = sorted(glob.glob(p))
        if not hits:
            raise SystemExit("no file matches " + p)
        files += hits
    return [f.replace("\\", "/") for f in files]


def all_rtl():
    return g("rtl/stage1_buffers/*.v", "rtl/stage2_sampler/*.v",
             "rtl/stage3_pe_array/*.v", "rtl/stage4_functional/*.v",
             "rtl/stage5_cache_reduction/*.v", "rtl/UAMH/*.v",
             "rtl/layer_desc_table.v", "rtl/bcnn_top.v", "rtl/axi/*.v")


PY = sys.executable
SLOW = ("full",)
GOLDEN = "scripts/dronet_golden.py"


def system(name, golden_args, plus=(), tb="tb_dronet_top.v"):
    """System test: generate golden data into sim/<name>, compile the testbench with it."""
    d = "sim/" + name
    return (all_rtl() + g("test_benches/" + tb), ["+nodump"] + list(plus), ["-I", d],
            [[PY, GOLDEN, "--out", d] + golden_args])


# name -> (sources, vvp plusargs, extra iverilog args[, pre-commands])
def tests():
    return {
        "stage1": (g("rtl/stage1_buffers/*.v", "test_benches/tb_stage1_top.v"), [], ["-I", "sim/rag_test"],
                   [[PY, GOLDEN, "--rag-test", "--out", "sim/rag_test"]]),
        "adder": (g("rtl/stage3_pe_array/adder_tree.v", "test_benches/tb_adder_tree.v"), [], []),
        "params": (g("rtl/stage1_buffers/weight_memory.v", "rtl/stage3_pe_array/quant_param_memory.v",
                     "rtl/layer_desc_table.v", "test_benches/tb_param_memories.v"), [], []),
        "stage2": (g("rtl/stage2_sampler/*.v", "test_benches/tb_bernoulli_sampler.v"), [], []),
        "stage3": (g("rtl/stage3_pe_array/*.v", "test_benches/tb_processing_engine.v"), [], []),
        "stage4": (g("rtl/stage2_sampler/*.v", "rtl/stage4_functional/*.v",
                     "test_benches/tb_functional_engine.v"), [], []),
        "scbuf": (g("rtl/stage4_functional/sc_buffer.v", "test_benches/tb_sc_buffer.v"), [], []),
        "stage5": (g("rtl/stage4_functional/dropout_engine.v", "rtl/UAMH/*.v",
                     "rtl/stage5_cache_reduction/*.v",
                     "test_benches/tb_cache_reduction_engine.v"), [], []),
        "monitor": (g("rtl/UAMH/convergence_monitor.v", "test_benches/tb_convergence_monitor.v"), [], []),
        "convnet": system("dronet_convnet", ["--preset", "convnet"]),
        "convnet_uamh": system("dronet_convnet", ["--preset", "convnet"],
                               ["+umps", "+utag", "+early_exit"]),
        "mini": system("dronet_mini", ["--preset", "mini"]),
        # UAMH at system level (replace tb_uamh_top): 16-line IC for 32 cached lines -> spills
        "uamh_spill": system("dronet_mini_ic16", ["--preset", "mini", "--ic-depth", "16"],
                             ["+utag", "+expect_spill"]),
        "uamh_spill_umps": system("dronet_mini_ic16", ["--preset", "mini", "--ic-depth", "16"],
                                  ["+umps", "+utag", "+expect_spill"]),
        "uamh_ee": system("dronet_mini_s16", ["--preset", "mini", "--S", "16"],
                          ["+early_exit", "+ee_eps=300", "+expect_ee"]),
        "uamh_all": system("dronet_mini_s16_ic16", ["--preset", "mini", "--S", "16", "--ic-depth", "16"],
                           ["+umps", "+utag", "+early_exit", "+ee_eps=300", "+expect_ee", "+expect_spill"]),
        # the same networks through the AXI ports only (bcnn_axi_top)
        "axi_convnet": system("axi_convnet", ["--preset", "convnet"], tb="tb_axi_top.v"),
        "axi_mini": system("axi_mini", ["--preset", "mini"], tb="tb_axi_top.v"),
        "axi_spill": system("axi_mini_ic16", ["--preset", "mini", "--ic-depth", "16"],
                            ["+utag", "+umps", "+expect_spill"], tb="tb_axi_top.v"),
        "axi_ee": system("axi_convnet_s16", ["--preset", "convnet", "--S", "16"],
                         ["+early_exit", "+ee_eps=300", "+expect_ee"], tb="tb_axi_top.v"),
        # full 200x200 DroNet in 10-row strips of layer 1 (about 10 minutes in Icarus)
        "full": system("dronet_full", ["--preset", "full", "--strip-rows", "10"], ["+perf"]),
        "mini_strips": system("dronet_mini_strips", ["--preset", "mini", "--strip-rows", "4"], ["+wstream", "+perf"]),
    }


def run(name, srcs, plus, extra, pre=()):
    os.makedirs(OUT, exist_ok=True)
    for d in ("stage2", "stage3", "stage4", "stage5"):   # unit-test VCD folders
        os.makedirs(os.path.join("sim", d), exist_ok=True)
    exe = os.path.join(OUT, name + ".out")
    log = os.path.join(OUT, name + ".log")
    t0 = time.time()
    for cmd in pre:
        c = subprocess.run(cmd, capture_output=True, text=True)
        if c.returncode != 0:
            with open(log, "w") as f:
                f.write(c.stdout + c.stderr)
            return "GOLDEN FAIL", time.time() - t0, (c.stdout + c.stderr).strip().splitlines()[-5:]
    cmd = ["iverilog", "-I", "rtl", "-I", "data", "-g2005-sv"] + extra + ["-o", exe] + srcs
    c = subprocess.run(cmd, capture_output=True, text=True)
    if c.returncode != 0:
        with open(log, "w") as f:
            f.write(c.stdout + c.stderr)
        return "COMPILE FAIL", time.time() - t0, (c.stdout + c.stderr).strip().splitlines()[:5]
    r = subprocess.run(["vvp", "-n", exe] + plus, capture_output=True, text=True)
    text = r.stdout + r.stderr
    with open(log, "w") as f:
        f.write(text)
    lines = text.splitlines()
    errors = [l for l in lines if "[ERROR]" in l]
    passed = any(("PASSED PERFECTLY" in l) or ("ALL TESTS PASSED" in l) or (l.strip() == "BM done") for l in lines)
    status = "PASS" if (passed and not errors) else "FAIL"
    return status, time.time() - t0, errors[:5]


def main():
    os.chdir(ROOT)
    t = tests()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--list" in sys.argv:
        print("\n".join(t))
        return 0
    # "full" (200x200, about 10 minutes) runs only when named or with --all
    names = args or [n for n in t if n not in SLOW or "--all" in sys.argv]
    bad = 0
    for n in names:
        if n not in t:
            print("unknown test", n)
            bad += 1
            continue
        status, dt, notes = run(n, *t[n])
        print("%-12s %-12s %7.1fs" % (n, status, dt))
        for l in notes:
            print("    " + l)
        bad += status != "PASS"
    print("%d of %d tests passed" % (len(names) - bad, len(names)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
