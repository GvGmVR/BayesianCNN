# Vivado reports

Readable summaries of what Vivado measured, one file per run. The raw report files are not kept in git.

| Report | Date | Design version | Result |
|---|---|---|---|
| [01_place_and_route_100mhz.md](01_place_and_route_100mhz.md) | 28 December 2026 | `ca20413` | Meets 100 MHz with 0.83 ns to spare, about 0.66 W estimated |
| [02_full_design_bitstream.md](02_full_design_bitstream.md) | 28 December 2026 | `a59c374` with processor and DMA | Meets 100 MHz with 1.20 ns to spare, about 3.6 W estimated for the whole chip, bitstream ready |

Synthesis results from before this run are in [docs/02_axi_dsp_timing_round.md](../docs/02_axi_dsp_timing_round.md).
