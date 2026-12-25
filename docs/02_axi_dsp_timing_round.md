# 02. AXI wrapper, DSPs and 100 MHz timing

What changed after commit `e56ed39`, December 2026. Document 01 describes the project before these changes.

## 1. Why this round

Vivado synthesis for the PYNQ-ZU showed that the design fits, with three problems:

| Problem | Cause | Fixed by |
|---|---|---|
| The top level needs about 1,550 pins | Every setting, input and result had its own wires | AXI wrapper |
| 100 MHz missed by 1.701 ns | The early-exit check compared 16 variances one after another in one clock cycle | Pipelined check |
| 256 multipliers built from LUTs | Vivado prefers LUTs for small 8×8 multipliers | `use_dsp` and a product register |

The default sizes in `bcnn_pkg.vh` were also those of the old design, so a synthesis run without extra settings did not measure the DroNet configuration.

## 2. What changed

### 2.1 DroNet sizes are the defaults

| Setting in `bcnn_pkg.vh` | Before | Now |
|---|---|---|
| `PC`, `PF` | 64 | 16 |
| `RAM_DEPTH` / `ADDR_WIDTH` | 1024 / 10 | 8192 / 13 |
| `IC_RAM_DEPTH` / `IC_ADDR_WIDTH` | 1024 / 10 | 512 / 9 |
| `SC_DEPTH` | 1280 in `bcnn_top.v` | 1250 |
| `MAX_POOL_W` | 256 in `bcnn_top.v` | 100 |
| `LOG2_PC`, `ADDR_TREE_WIDTH`, `SIPO_CNT_WIDTH` | 6, 22, 6 | 4, 20, 4 |

`WEIGHT_DEPTH` (2048) and `BIAS_DEPTH` (1024) already had the right values. `tb_processing_engine.v` assumed 64 channels and now works for any PC that divides 64.

A network whose maps are larger than these sizes needs larger values here.

### 2.2 Multipliers in DSP blocks

Files: `multiplier_array.v`, `adder_tree.v`, `mac_unit.v`, `processing_unit.v`, `bcnn_top.v`.

Each multiplier has `(* use_dsp = "yes" *)` and a register on its product. A DSP block already contains that register, so it costs nothing extra, and it splits "multiply, then add 16 numbers" into two shorter steps.

The adder tree behind the multipliers has the opposite attribute, `(* use_dsp = "no" *)`. Section 5 explains why.

The compute pipeline is now 8 cycles long instead of 7. Three things had to move with it:

| Signal | Before | Now |
|---|---|---|
| End of window (`window_done`) | delayed 1 cycle | delayed 2 cycles |
| Filter tile that selects scale and bias | delayed 2 cycles | delayed 3 cycles |
| Drain at the end of a layer | 11 cycles | 12 cycles |

### 2.3 Weights in UltraRAM

File: `weight_memory.v`. The memory has `(* ram_style = "ultra" *)`. Vivado already chose UltraRAM, and the attribute makes sure it stays that way.

### 2.4 Pipelined early-exit check

Files: `convergence_monitor.v`, `output_reducer.v`.

The check finds the largest change of any variance since the last sample and compares it with the tolerance.

| | Before | Now |
|---|---|---|
| Cycle 1 | 16 subtractions, 16 comparisons in a chain, and the decision | 16 subtractions side by side |
| Cycles 2 to 5 | | Pairwise maximum: 16 → 8 → 4 → 2 → 1 |
| Cycle 6 | | Compare with the tolerance, count, decide |

The decision is the same, 5 cycles later, once per Monte Carlo sample. `output_reducer.v` now waits for the new `decision_valid` signal.

### 2.5 AXI wrapper

New files: `rtl/axi/bcnn_axi_top.v` (the new top level) and `rtl/axi/axis_packet_fifo.v` (output buffer). Both are our own Verilog.

```
  Zynq ARM ── SmartConnect ── AXI-Lite ─────────┐
                                                │
  Memory ◄──► AXI DMA ── stream in  ───────► bcnn_axi_top ── interrupt ──► Zynq ARM
                      ◄─ stream out ──────── ( bcnn_top inside )
                                                │
              AXI DMA 2 ◄─ spilled lines ───────┘   only with U-Tagging
```

| Port | Width | Carries |
|---|---|---|
| `s_axi` | 32-bit AXI4-Lite, 4 KB | Settings, start, status, results, counters |
| `s_axis` | 128-bit AXI4-Stream | Weights or layer inputs, chosen by `STREAM_MODE` |
| `m_axis_out` | 128-bit AXI4-Stream | Layer outputs. `tlast` marks the end of each layer. |
| `m_axis_spill` | 128-bit AXI4-Stream | Lines spilled by U-Tagging. Tie `tready` to 1 if it is not used. |
| `irq` | 1 bit | Inference finished |

**The accelerator can now pause.** The core sends its outputs without asking whether the receiver is ready. For some layers it starts the next one without waiting for the host, so a DMA that is set up a little late would have lost data. The read address generator therefore has a new `stall` input. When fewer than 32 places are free in the output buffer, the core stops reading, finishes what is in the pipeline, and continues when there is room. This was not in the original list of changes.

## 3. How the software uses it

### 3.1 Register map

Byte addresses. RO means read only.

| Address | Name | Content |
|---|---|---|
| 0x000 | CTRL | Write 1 to: bit 0 start, bit 1 clear all weights-ready flags, bit 2 load the seed, bit 3 empty the output buffers |
| 0x004 | STATUS (RO) | Bit 0 busy, 1 results valid, 2 sampler ready, 3 early exit taken, 4 waiting for the exit decision, 8 shortcut overflow, 9 output overflow, 10 spill overflow |
| 0x008 | IRQ_EN | Bit 0: interrupt when finished |
| 0x00C | IRQ_STAT | Bit 0: finished. Write 1 to clear. |
| 0x010 | NET_CFG | Bits 5:0 layers N, 13:8 Bayesian layers B, 22:16 samples S |
| 0x014 | UAMH_CFG | Bit 0 UMPS, 1 U-Tagging, 2 early exit, 15:8 UMPS threshold, 23:16 zero threshold, 31:24 high count |
| 0x018 | EXIT_CFG | Bits 15:0 tolerance, 22:16 minimum samples |
| 0x01C | STREAM_MODE | 0 = layer inputs, 1 = weights |
| 0x020 | WEIGHT_ROW | First row of the next weight transfer |
| 0x024 | WREADY | Write a layer number: its weights are loaded |
| 0x028 | WEIGHT_CNT (RO) | Weight words received |
| 0x02C / 0x030 / 0x034 | IN_CNT / OUT_CNT / SPILL_CNT (RO) | Words since start |
| 0x040 to 0x04C | SEED | 128-bit seed, lowest word first |
| 0x050 to 0x060 | DESC | 160-bit layer descriptor, lowest word first |
| 0x064 | DESC_COMMIT | Write a layer number: store DESC for that layer |
| 0x070 | QP_ADDR | First scale and bias entry |
| 0x074 | QP_SCALE | Scale of the next entry |
| 0x078 | QP_BIAS | Bias of the next entry. Stores the entry and moves to the next one. |
| 0x080 | POSITION (RO) | Bits 5:0 layer, 14:8 sample |
| 0x084 | SAMPLES (RO) | Samples run |
| 0x088 / 0x08C / 0x090 / 0x094 | Cache counters (RO) | Lines, bytes, high-uncertainty lines cached, low-uncertainty lines spilled |
| 0x098 | CYCLES (RO) | Clock cycles of the last inference |
| 0x0FC | ID (RO) | Bits 7:0 PC, 15:8 PF, 31:16 version |
| 0x100 + 4k | MEAN (RO) | Four signed bytes per word. DroNet: byte 0 steering, byte 1 collision. |
| 0x180 + 4k | VAR (RO) | Two 16-bit variances per word |
| 0x400 + 16 × layer | Layer counters (RO) | Input, compute, stall and prefetch cycles |

### 3.2 Order of steps

**Once, after power-up**

1. Write every layer descriptor (layers count from 1), then every scale and bias.
2. Write NET_CFG and the UAMH settings.
3. Set STREAM_MODE to 1 and WEIGHT_ROW to 0, and send the weights with the DMA: for each row, filter 0 to filter 15.
4. Wait until WEIGHT_CNT shows all the words. Set STREAM_MODE to 0 and write WREADY for each layer.
5. Write SEED, then CTRL = 4.

**For every frame**

1. Start a DMA receive for the first layer output, then write CTRL = 1.
2. Send the layer inputs in order. Each layer output that arrives is the input of a later layer.
3. Start the next receive after each layer. Being late is safe, because the accelerator waits.
4. After the interrupt, read SAMPLES, MEAN and VAR.

### 3.3 Things to watch

- Do not change settings while STATUS shows busy.
- If early exit ends the run while U-Tagging lines are still being sent back, the rest of that DMA transfer stays unread. Reset that DMA channel before the next frame.
- Set the DMA stream width to 128 bits, and allow transfers of at least 74 KB: one input strip is 23 × 200 words of 16 bytes.

## 4. Tests

All tests compare with the Python model, value by value.

Run on the laptop with Icarus Verilog 14 at commit `c09a547`. After the adder tree fix (`d939057`, synthesis attributes only), `adder`, `stage3`, `mini` and `axi_mini` were run again and pass.

| Test | Result |
|---|---|
| Default set | 21 of 21 pass |
| Full 200×200 DroNet, S = 4 | All 9,640 output words, mean and variance exact. 646,268 cycles, which is 23 more than before: one more drain cycle for each of the 23 layers run. |
| Mini DroNet through AXI | Two runs, 440 of 440 output words exact in each. The output buffer filled up and the accelerator paused for thousands of cycles, with no data lost. |
| U-Tagging through AXI | 16 spilled lines went out and came back for every sample, results exact |
| Early exit through AXI | Stopped after 8 of 16 samples, results exact |

Vivado's own simulator (xsim) gives the same results for `tb_dronet_top`, `tb_axi_top`, `tb_convergence_monitor`, `tb_stage1_top` and `tb_processing_engine`, and compiles all the code as plain Verilog without errors.

New tests:

- `monitor`: the pipelined check against the original algorithm.
- `axi_convnet`, `axi_mini`, `axi_spill`, `axi_ee`: whole networks through the AXI ports only. The test host adds random gaps and long pauses, and runs every inference twice.
- `stage1` now adds random pauses to the read address generator.

## 5. Vivado results

Vivado 2024.1, out of context, 100 MHz clock, sizes from `bcnn_pkg.vh`. Command: `scripts/vivado/synth_check.tcl`.

| | Before (`bcnn_top`) | Now (`bcnn_axi_top`) |
|---|---|---|
| Worst setup slack | −1.701 ns | **+4.214 ns** |
| Failing setup endpoints | 5 | 0 |
| Worst hold slack | +0.053 ns | +0.046 ns |
| LUT | 37.6k (32%) | 23.6k (20%) |
| Registers | not recorded | 9.9k (4%) |
| Block RAM tiles | 72.5 (50%) | 76.5 (53%) |
| UltraRAM | 34 (53%) | 34 (53%) |
| DSP | 38 (3%) | 294 (24%) |

The longest path now runs from the accumulator through the requantizer and takes 5.8 ns.

These are estimates made before placement. Place and route adds wiring delay, so the final answer comes from there.

**One attempt failed first.** With the multipliers in DSPs, Vivado also moved the adder tree into them, as one chain of 16 additions. That took 14.1 ns, and the design missed 100 MHz by 4.186 ns. `adder_tree.v` now has `(* use_dsp = "no" *)`, which keeps the tree in normal logic.

## 6. Known limits after this round

- The host still moves layer outputs through memory.
- One multiplication per DSP. Packing two into one would halve the 256 DSPs.
- Timing after place and route, and power, are not measured yet.
- The block design and the Python driver for the board are not written yet.
- Nothing has run on the board yet.

## 7. Commits

| Commit | Title | Section |
|---|---|---|
| `278753b` | Make the DroNet sizes the defaults (PC=PF=16) | 2.1 |
| `00f7293` | Put the multipliers in DSP blocks and the weights in UltraRAM | 2.2, 2.3 |
| `0f12a80` | Pipeline the early-exit check for 100 MHz | 2.4 |
| `c09a547` | Add the AXI wrapper and let the accelerator pause | 2.5 |
| `d939057` | Keep the adder tree out of the DSPs | 2.2, 5 |
| `5142290` | Add docs/: project specification and the AXI, DSP and timing round | Documents 01 and 02 |
| next | Make the random test stimulus work in Vivado's simulator | 4 |

## 8. Using the new files in the Vivado test project

`E:\Xilinx\Projects\FYP\test` reads the Verilog files directly from `D:\College\FYP\BCNN-UAMH\rtl`, so changed files are picked up without copying. Only new files have to be added. In the Tcl console:

```tcl
add_files {D:/College/FYP/BCNN-UAMH/rtl/axi/bcnn_axi_top.v D:/College/FYP/BCNN-UAMH/rtl/axi/axis_packet_fifo.v}
set_property top bcnn_axi_top [current_fileset]
update_compile_order -fileset sources_1
```

To simulate the wrapper with the mini DroNet data that the project already has:

```tcl
add_files -fileset sim_1 D:/College/FYP/BCNN-UAMH/test_benches/tb_axi_top.v
set_property top tb_axi_top [get_filesets sim_1]
```

Synthesis of `bcnn_axi_top` works by itself. Implementation needs the block design, because the streams are internal connections and do not fit on the chip's pins.
