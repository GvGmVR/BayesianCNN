** Compile and run with Icarus Verilog (Windows cmd, from the repository root)

/* Everything (regression runner, about 3 minutes; logs in sim/regress/):

python scripts\run_tests.py

/* One test, or the list of tests:

python scripts\run_tests.py mini
python scripts\run_tests.py --list

/* Full 200x200 DroNet (about 9 minutes):

python scripts\run_tests.py full

/* System test by hand (rtl/rtl_files.f lists every RTL file, so cmd needs no wildcards):

python scripts\dronet_golden.py --preset mini --out sim/dronet_mini
iverilog -I rtl -I sim/dronet_mini -g2005-sv -o sim/dronet_mini/tb.out -c rtl/rtl_files.f test_benches/tb_dronet_top.v
vvp -n sim/dronet_mini/tb.out +nodump

/* Waveform (drop +nodump above):

gtkwave sim/dronet_top_simulation.vcd

/* Unit-test commands for each stage are in documentation.md, Section 6.4.
