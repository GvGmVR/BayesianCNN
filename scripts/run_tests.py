#!/usr/bin/env python3
"""Regression runner for the BCNN accelerator testbenches (Icarus Verilog).

Run from the repository root:
    python scripts/run_tests.py            # every test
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
             "rtl/layer_desc_table.v", "rtl/bcnn_top.v")


PY = sys.executable
GOLDEN = "scripts/dronet_golden.py"


def system(name, golden_args, plus=()):
    """System test: generate golden data into sim/<name>, compile tb_dronet_top with it."""
    d = "sim/" + name
    return (all_rtl() + g("test_benches/tb_dronet_top.v"), ["+nodump"] + list(plus), ["-I", d],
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
        # tb_bcnn_top / tb_uamh_top / tb_benchmark use the pre-descriptor ports: rewritten in Step 6
        "convnet": system("dronet_convnet", ["--preset", "convnet"]),
        "convnet_uamh": system("dronet_convnet", ["--preset", "convnet"],
                               ["+umps", "+utag", "+early_exit"]),
        "mini": system("dronet_mini", ["--preset", "mini"]),
        "mini_strips": system("dronet_mini_strips", ["--preset", "mini", "--strip-rows", "4"], ["+wstream", "+perf"]),
    }


def run(name, srcs, plus, extra, pre=()):
    os.makedirs(OUT, exist_ok=True)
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
    names = args or list(t)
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
