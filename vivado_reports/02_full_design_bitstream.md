# 02. The complete design with bitstream

28 December 2026. ARM processor, DMA and accelerator together, at 100 MHz. Built by `scripts/vivado/build_block_design.tcl` from the RTL of commit `a59c374`. How to run it on the board is in [docs/03_board_bring_up.md](../docs/03_board_bring_up.md).

## The result in short

| Question | Answer |
|---|---|
| Does the complete design run at 100 MHz? | **Yes.** The slowest path has 1.20 ns to spare in each 10 ns clock cycle. |
| Does it fit on the chip? | **Yes.** 26% of the logic, 24% of the DSPs, 58% of the block RAM, 53% of the UltraRAM. |
| How much power does it use? | **About 3.6 W** as an estimate. The ARM processor and memory interface take 2.7 W of it, the accelerator 0.33 W. |
| Is the bitstream ready? | **Yes**, `board/bcnn.bit` with `board/bcnn.hwh`. |
| Has it run on the board? | **Not yet.** |

## Timing

| Check | Accelerator alone (report 01) | Complete design |
|---|---|---|
| Setup (WNS) | +0.826 ns | **+1.201 ns** |
| Hold (WHS) | +0.019 ns | **+0.010 ns** |
| Reset signals, setup / hold | not checked | +3.085 / +0.564 ns |
| Failing endpoints | 0 of 51,540 | **0 of 103,861** |

- **The timing got better although the design got bigger.** The two runs differ in more than the design: this one lets Vivado try harder (strategy `Performance_ExplorePostRoutePhysOpt`), while report 01 used the default settings.
- **The slowest path is in the accelerator:** from an input buffer memory, through the padding and ReLU selection, to a multiplier in processing unit 4. It takes 8.37 ns, 61% of it in wires.
- **The smallest hold slack is inside Vivado's DMA block**, not in our code. It is small but positive, so it passes.
- Every path has a clock, and there are no inputs or outputs without a timing limit. This was still open in report 01.

The extra registers that report 01 suggested as a possible improvement are not needed.

## Size

| Resource | Used | Available | Share |
|---|---|---|---|
| LUT | 29,898 | 117,120 | 25.5% |
| Registers | 22,147 | 234,240 | 9.5% |
| Block RAM tiles | 84 | 144 | 58.3% |
| UltraRAM | 34 | 64 | 53.1% |
| DSP | 294 | 1,248 | 23.6% |

| Block | LUT | Registers | Block RAM tiles | UltraRAM | DSP |
|---|---|---|---|---|---|
| Accelerator | 22,148 | 9,912 | 76.5 | 34 | 294 |
| Main DMA | 2,194 | 3,460 | 5 | 0 | 0 |
| Spill DMA | 1,487 | 2,440 | 2.5 | 0 | 0 |
| SmartConnect to the memory | 3,134 | 5,238 | 0 | 0 | 0 |
| SmartConnect for control | 838 | 974 | 0 | 0 | 0 |
| Interrupts and reset | 103 | 123 | 0 | 0 | 0 |

The blocks around the accelerator cost about 7,750 LUTs and 12,240 registers.

## Power

| Part | Power |
|---|---|
| ARM processor and memory interface | 2.729 W |
| Accelerator | 0.325 W |
| DMAs and SmartConnects | 0.079 W |
| Static, whole chip | 0.438 W |
| **Total** | **3.570 W** |

The estimated chip temperature is 33 °C in a 25 °C room.

**How far to trust this:** Vivado rates its confidence as "Medium".

- The value for the ARM processor is Vivado's standard assumption, not a measurement.
- The accelerator value uses standard signal activity, not that of a real frame.
- It covers the chip only. The memory chips, the camera, the motors and the rest of the board come on top.

For comparisons with the paper, use the accelerator value and say that it is an estimate.

## Speed

In simulation, the full 200×200 DroNet with 4 Monte Carlo samples takes **652,523 clock cycles, or 6.5 ms at 100 MHz**. That run used the Python driver and a simple model of the DMA. The model does not include the real delays of the DDR memory, so the board can be slower. All layer inputs were prepared beforehand, so this is not the frame rate of the car.

## Vivado's warnings

No errors and no critical warnings. All 53,608 nets are routed. The place and route step gave 360 normal warnings. Most of them come from the constraint files of Vivado's own blocks, or suggest more registers around the DSPs for a faster clock.

## How it was run

Vivado 2024.1, board part `tul.com.tw:pynqzu:part0:1.1`, 26 minutes on the laptop.

```
E:\Xilinx\Vivado\2024.1\bin\vivado.bat -mode batch -source scripts/vivado/build_block_design.tcl
```

The raw reports are in `sim/bd/reports/`, which git ignores.

| File | Size | SHA-256 |
|---|---|---|
| `board/bcnn.bit` | 7,797,808 bytes | `927d0a3ac88ba8c4e0bc2ab267448b8887065658e34ada84d5c74df78cac127c` |
| `board/bcnn.hwh` | 549,469 bytes | `242a3025732c535f47dd75b65e081a4a8f771acfc3025cccee8ff10f1a9700e2` |
