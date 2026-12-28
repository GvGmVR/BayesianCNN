# 01. Place and route at 100 MHz

28 December 2026. Accelerator with its AXI wrapper (`bcnn_axi_top`), commit `ca20413`, PC = PF = 16, DroNet memory sizes.

## The result in short

| Question | Answer |
|---|---|
| Does it run at 100 MHz? | **Yes.** The slowest path has 0.83 ns to spare in each 10 ns clock cycle. |
| Does it fit on the chip? | **Yes.** About 20% of the logic, 24% of the DSPs and 53% of the memories. |
| How much power does it use? | **About 0.66 W**, as an estimate, for the accelerator alone. |
| Were all wires connected? | Yes, all 37,648 connections, with no errors. |

## What place and route does

Synthesis turns the Verilog into a list of parts: LUTs, registers, DSPs and memories. It only guesses how long the wires between them will be. **Place** gives every part a position on the chip. **Route** connects them with real wires. After that, Vivado knows the real length and delay of every wire, so these timing figures replace the earlier estimates.

The accelerator was built by itself, without the ARM processor and the DMA around it. Vivado calls this "out of context".

## Timing

A signal has to travel from one register to the next within one clock cycle. The time that is left over is called **slack**. Positive slack is good, and negative slack means the design is too slow.

| Check | What it means | After synthesis | After routing |
|---|---|---|---|
| Setup (WNS) | Does the signal arrive before the next clock edge? | +4.214 ns | **+0.826 ns** |
| Hold (WHS) | Does the signal stay long enough after the clock edge? | +0.046 ns | **+0.019 ns** |
| Failing paths | Endpoints that miss the limit, out of 51,540 | 0 | **0** |

The total negative slack is 0 for both setup and hold.

- **Setup dropped by 3.4 ns** because the real wires are longer than synthesis assumed. The design still passes.
- **The hold slack looks tiny, but it passes.** The router normally adds just enough delay to make hold positive. Unlike setup, hold does not get better with a slower clock, so it is important that it passes.
- The highest clock this result suggests is about 109 MHz (10 ns − 0.826 ns = 9.17 ns). Only 100 MHz was checked.

### The slowest path

All ten slowest paths in the report are the same route, ending in different bits of one multiplier.

| | |
|---|---|
| From | `rag_pad_d1`, a flag in the input buffer that says "this pixel is padding, use zero" |
| To | A multiplier in processing unit 8 |
| Total delay | 9.16 ns |
| Spent in logic | 2.03 ns (22%) |
| Spent in wires | **7.13 ns (78%)** |

Each input value goes to all 16 processing units, which are spread over the chip. The flag also has to reach every input channel. So the time is lost on long wires, not on calculations.

The early-exit check and the adder tree, which were too slow before, are not among these paths any more.

## Size

| Resource | Used | Available | Share | After synthesis |
|---|---|---|---|---|
| LUT | 22,856 | 117,120 | 19.5% | 23,591 |
| Registers | 9,913 | 234,240 | 4.2% | 9,913 |
| Block RAM tiles | 76.5 | 144 | 53.1% | 76.5 |
| UltraRAM | 34 | 64 | 53.1% | 34 |
| DSP | 294 | 1,248 | 23.6% | 294 |

There is room left for the DMA and the other blocks around the accelerator. Memory is the resource that would run out first.

### Per block

| Block | LUT | Registers | Block RAM tiles | UltraRAM | DSP | Dynamic power |
|---|---|---|---|---|---|---|
| Input buffers and address generator | 668 | 373 | 64 | 0 | 3 | 0.026 W |
| Weight memory | 9 | 0 | 0 | 32 | 0 | 0.102 W |
| Scale and bias memory | 2,703 | 512 | 0 | 0 | 0 | 0.008 W |
| Random mask generator | 594 | 1,218 | 0 | 0 | 0 | 0.004 W |
| 16 processing units | 4,946 | 1,607 | 0 | 0 | 288 | 0.088 W |
| Pooling, shortcut addition, dropout | 2,734 | 434 | 0 | 0 | 0 | 0.016 W |
| Shortcut buffer | 477 | 23 | 0 | 2 | 0 | 0.020 W |
| Cache, sample control, mean and variance | 9,494 | 4,208 | 8.5 | 0 | 1 | 0.056 W |
| AXI registers | 1,344 | 656 | 0 | 0 | 0 | not listed separately |
| AXI output buffers | 77 | 318 | 4 | 0 | 0 | not listed separately |

The controller and the layer table make up most of the rest. Vivado shares some LUTs between blocks, so the rows do not add up exactly to the total.

## Power

| Part | Power | Meaning |
|---|---|---|
| Static | 0.323 W | Used by the chip as soon as it is switched on |
| Dynamic | 0.333 W | Used by the accelerator while it works |
| **Total** | **0.656 W** | |

Where the dynamic power goes:

| UltraRAM | Logic | Wires | DSPs | Block RAM | Clock |
|---|---|---|---|---|---|
| 0.099 W | 0.064 W | 0.060 W | 0.051 W | 0.031 W | 0.029 W |

The estimated chip temperature is 26.5 °C in a 25 °C room.

**How far to trust this:** Vivado rates its own confidence as "Medium".

- It did not know how often the signals really change, so it used standard values. A simulation of a real frame can provide the true values.
- It assumed a heat sink with moving air.
- The ARM processor, the DDR memory, the camera and the motors are **not** included. The board as a whole will use clearly more than this.

The 325 W from an earlier run was not real. That run was not set up for a power estimate.

## What this means for the car

- The full DroNet with 4 Monte Carlo samples takes 646,268 clock cycles. At 100 MHz that is **6.5 ms per frame, or about 155 frames per second**.
- That is the time of the accelerator alone. The real frame rate will be lower, because the ARM still has to move data between the layers. How much lower is not known yet.
- With the estimated 0.656 W, one frame costs about 4.2 mJ in the accelerator.

## What is still unknown

- **Timing in the complete design.** With the ARM connection and the DMA on the same chip, Vivado places everything again. The 0.83 ns can shrink, so this has to be checked again. The signals entering and leaving the accelerator were not timed in this run (189 inputs and 299 outputs), and the clock was treated as ideal.
- **The real frame rate and power.** Both need the board.
- **How well the car drives.** The network has not been trained yet.

## A possible improvement

Adding registers where the input value is sent out to the 16 processing units would cut the slowest path into shorter pieces. That would give more spare time for the complete design, at the cost of about one extra clock cycle per layer. It is not needed for this result. It becomes useful if the complete design misses 100 MHz.

## Vivado's warnings

There were no errors and no critical warnings. The design rule check gave 890 warnings and the methodology check 1,173.

| Warning | Count | Meaning |
|---|---|---|
| DSP pipelining (DPIP, DPOP) | 889 | More registers around the DSPs would allow a faster clock. Not needed at 100 MHz. |
| Asynchronous reset next to DSPs (DPIR-2) | 649 | Also only matters for speed and power |
| Missing input or output delay (TIMING-18) | 492 | Expected, because the accelerator was built by itself |
| Memory built from LUTs (SYNTH-5) | 32 | Vivado's choice for small, fast memories |
| Signal without a destination (RTSTAT-10) | 1 | Harmless, an unused signal |

## How it was run

Vivado 2024.1, chip `xczu5eg-sfvc784-1-e`, default settings, 12.7 minutes on the laptop. It starts from the checkpoint that `scripts/vivado/synth_check.tcl` writes.

```tcl
open_checkpoint sim/vivado_synth/bcnn_axi_top/bcnn_axi_top_synth.dcp
opt_design
place_design
route_design
report_timing_summary
report_utilization
report_power
```
