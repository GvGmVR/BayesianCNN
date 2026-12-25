# BayesCNN Hardware Accelerator — Architecture Reference Manual

Reference paper: H. Fan, M. Ferianc, Z. Que, S. Liu, X. Niu, M. Rodrigues, W. Luk, *"FPGA-based Acceleration for Bayesian Convolutional Neural Networks"*, IEEE TCAD (`BCNN.pdf` in the repository root). Section, figure, table, algorithm and equation numbers below refer to that paper.

---

## Contents

1. [Executive Architecture Overview](#1-executive-architecture-overview)
2. [Global Configuration & Parameters](#2-global-configuration--parameters-rtlbcnn_pkgvh)
3. [Module-by-Module Walkthrough](#3-module-by-module-walkthrough)
   - [Stage 1 — Memory Subsystem](#stage-1--memory-subsystem-rtlstage1_buffers)
   - [Stage 2 — Bernoulli Sampler](#stage-2--bernoulli-sampler-rtlstage2_sampler)
   - [Stage 3 — Processing Engine](#stage-3--processing-engine-rtlstage3_pe_array)
   - [Stage 4 — Functional & Dropout Engine](#stage-4--functional--dropout-engine-rtlstage4_functional)
   - [Stage 5 — Cache & Reduction Engine](#stage-5--cache--reduction-engine-rtlstage5_cache_reduction)
   - [Master Top-Level](#master-top-level-rtlbcnn_topv)
4. [UAMH Innovations (`rtl/UAMH/`)](#4-uamh-innovations-rtluamh)
   - [Innovation 1 — Uncertainty-Modulated Precision Storage (UMPS)](#41-innovation-1--uncertainty-modulated-precision-storage-umps)
   - [Innovation 2 — Closed-Loop Early-Exit Sample Throttling](#42-innovation-2--closed-loop-early-exit-sample-throttling)
   - [Innovation 3 — Uncertainty-Tagged Cache Lines (U-Tagging)](#43-innovation-3--uncertainty-tagged-cache-lines-u-tagging)
5. [Verification Suite & Results](#5-verification-suite--results)
6. [Build, Simulation & Toolchain Guide](#6-build-simulation--toolchain-guide)
7. [Known Limitations & Deviations from the Paper](#7-known-limitations--deviations-from-the-paper)

---

## 1. Executive Architecture Overview

### 1.1 Summary

This repository implements, in synthesizable Verilog, the Monte Carlo Dropout (MCD) BayesCNN accelerator of Fan et al. The design follows the paper's overview (Fig. 4, Section III-A1): a **Neural Network Engine (NNE)** made of smart data/weight buffers, a processing engine (PE), a functional engine (FE) and a dropout engine (DE), plus a **Bernoulli sampler** that generates dropout masks in the background. On top of the paper's NNE, Stage 5 implements **Intermediate-layer Caching (IC)** (Section IV-B, Fig. 11(c)) and an on-chip **output reducer** that averages the S Monte Carlo samples (Eq. 1) and reports a per-channel variance as the uncertainty estimate.

The package defaults are the DroNet sizes for the PYNQ-ZU: $P_V = 1$, $P_C = P_F = 16$, INT8 linear quantization. The paper's implemented design point (Section VI-A) is $P_C = P_F = 64$. The paper's board design ran at 225 MHz on an Intel Arria 10 SX660; the RTL headers and testbenches here use a 220 MHz clock (4.54 ns period).

The network is executed layer by layer on a single NNE (Section III-A2). For a network with N layers of which the last B are Bayesian, the first sample runs all N layers; every subsequent sample skips layers 1..N−B and replays the cached output of layer N−B from on-chip memory with a fresh dropout mask.

Beyond the paper, `rtl/UAMH/` adds three optional innovations around the IC buffer and the Monte Carlo loop ([Section 4](#4-uamh-innovations-rtluamh)):

- **UMPS** stores low-activity channel pairs of the cached layer as two INT4 nibbles in one byte, so the same IC memory holds up to 2× more pixels, losslessly.
- **Early exit** stops the Monte Carlo loop as soon as the running per-channel variance has stopped changing, and finalizes the mean and variance over the samples actually run.
- **U-Tagging** tags every cached line by information content. Under memory pressure, flat lines are spilled to DRAM rather than filling on-chip memory, and spilled lines are brought back in order during replay.

All three are disabled by default (`umps_en = utag_en = early_exit_en = 0`). With them disabled, the accelerator behaves as the paper baseline.

**Target network (branch `dronet-rtl`).** The design now runs a complete PULP-DroNet style network: INT8, batch norm folded into the convolutions, a 5×5 stride-2 first layer with a fused 2×2 max pool, three residual blocks (1×1 stride-2 shortcut, 3×3 stride-2 and 3×3 stride-1 convolutions with the shortcut added on chip) and a fully connected layer with 2 outputs (steering, collision) written as a 7×7 convolution. Only the last layer is Bayesian (B = 1): its input is dropped out with a fresh mask in every Monte Carlo sample, and the output reducer gives the mean and the variance of the 2 outputs. The sigmoid of the collision output is left to the host. Every layer is described by a **layer descriptor** in an on-chip table (geometry, kernel, stride, padding, operators, weight and bias base addresses), so the controller runs the whole network after one `start_inference`. The verified engine size is PC = PF = 16; PC = PF = 64 still elaborates.

### 1.2 Block diagram

```
                         ┌──────────────────────────────────────────────┐
                         │          Off-chip DRAM / Host Bus            │
                         └───────┬──────────────────────────▲───────────┘
            dram_data_in (PC×8b) │ weight / desc / qparam   │ layer_features_out (PF×PV×8b)
                                 ▼                          │
 ┌─────────────────────────────────────────────────────────────────────────────────────┐
 │ bcnn_top.v : Layer-level Controller  (ingress → compute → drain → advance)          │
 │                                                                                     │
 │  ┌──────────────────────── STAGE 1: Smart Buffers ───────────────────────┐          │
 │  │ data_ingress_engine ─► Ping/Pong RAM banks (PC×PV) ─► crossbar ─► tree │◄─┐       │
 │  │ read_addr_gen (Alg. 1) ──────┘                          fan-out (×PF)  │  │IC     │
 │  │ weight_memory (PF banks, resident) · layer_desc_table · qparam memory │  │replay │
 │  └───────────────┬──────────────────────────────┬────────────────────────┘  │       │
 │      pe_data_out │ (PF×PV×PC×8b)  pe_weight_out │                           │       │
 │                  ▼                              ▼                           │       │
 │  ┌──────────────────── STAGE 3: Processing Engine (PF PUs) ─────────────┐   │       │
 │  │ PU: PC multipliers → log2(PC) adder tree → 32b accumulator →          │   │       │
 │  │     linear quantizer (INT8) → ReLU                                    │   │       │
 │  └───────────────────────────────┬───────────────────────────────────────┘   │       │
 │              pe_features_out     ▼ (PF×PV×8b)                                │       │
 │  ┌──────────── STAGE 4: Functional Engine ───────────┐   ┌──────────────────┐ │       │
 │  │ SC add (SC buffer) → pool ─┬──► Dropout Engine ───┼──►│ egress to DRAM   │ │       │
 │  │                 premask tap│      O = Y ⊙ M       │   └──────────────────┘ │       │
 │  └────────────────────────────┼──────────▲───────────┘                       │       │
 │                               │          │ mask (PF bits)                    │       │
 │                               │   ┌──────┴────────────────────────┐          │       │
 │                               │   │ STAGE 2: Bernoulli Sampler    │◄─ pop ───┤       │
 │                               │   │ LFSR(s) → AND → SIPO → FIFO   │ (arbit.) │       │
 │                               │   │ runs in the background        │          │       │
 │                               │   └──────┬────────────────────────┘          │       │
 │                               ▼          ▼ mask                              │       │
 │  ┌──────────────── STAGE 5: Cache & Reduction Engine ─────────────────────┐  │       │
 │  │ mc_sample_controller (layer 1..N, sample 1..S, routing flags)          │  │       │
 │  │ ic_buffer (layer N−B, pre-dropout) ─► replay dropout_engine ───────────┼──┘       │
 │  │ output_reducer (layer N of each sample) → mean_prediction,             │          │
 │  │                                            uncertainty_score           │          │
 │  └────────────────────────────────────────────────────────────────────────┘          │
 └─────────────────────────────────────────────────────────────────────────────────────┘
```

### 1.3 Paper concept → hardware mapping

| Paper concept | Paper reference | Hardware implementation |
|---|---|---|
| Channel parallelism $P_C$ | Table I, Section III-A1/III-A2 | `PC` macro: RAM banks per group, multipliers per PU, adder-tree width (`multiplier_array.v`, `adder_tree.v`, `smart_data_buffer.v`) |
| Vector parallelism $P_V$ | Table I, Section III-A1, Fig. 6/8 | `PV` macro: RAM bank groups. Only $P_V = 1$ is implemented (see Section 7) |
| Filter parallelism $P_F$ | Table I, Section III-A1, Fig. 6 | `PF` macro: data tree fan-out, PF parallel PUs (`processing_engine.v`), PF-bit masks |
| Monte Carlo Dropout $O_i = Y_i \odot M_i$ | Section II-B1, Eq. 2 | `dropout_engine.v`: filter-wise mask, one bit per output filter |
| Bernoulli sampling with $N_{lfsr}$ LFSRs | Section III-A3, Fig. 5 | `lfsr_128bit.v`, `bernoulli_sampler.v` (AND of `N_LFSR` bits), `sipo_shift_reg.v`, `mask_fifo.v` |
| Overlapping sampling with computation | Section IV-A, Fig. 10 | Sampler always enabled in `bcnn_top.v`; mask FIFO filled ahead of use; pauses when full |
| Partial Bayesian inference ($B \le N$) | Section II-B2 | `mc_sample_controller.v`: `bayesian_layers_B`, MCD only on the inputs of the last B layers |
| Intermediate-layer Caching (IC) | Section IV-B, Fig. 11(c) | `ic_buffer.v`, replay path in `cache_reduction_engine.v`, source mux in `bcnn_top.v` |
| Predictive mean over S samples | Section II-B, Eq. 1 | `output_reducer.v`: `mean_prediction` |
| Uncertainty quantification | Section II-B, Section VI-A (aPE, ECE) | `output_reducer.v`: per-channel variance `uncertainty_score` (hardware proxy; the paper measures aPE/ECE in software) |
| Algorithm 1 loop nest | Section III-B1 | `read_addr_gen.v` (f/PF, h, w, kh, kw, c/PC loops, with stride and zero padding) |
| Data arrangement | Section III-A4, Fig. 7 | `data_ingress_engine.v` and `read_addr_gen.v` address map: channel tile outermost, then rows, then columns |
| Shortcut addition | Section III-B2, Fig. 9 | `sc_addition_unit.v` with the on-chip `sc_buffer.v` |
| 2D pooling | Section II-A Fig. 3, Section III-B3 | `pooling_unit_2d.v` |
| 8-bit linear quantization | Section III-A2, Section VI-A | `linear_quantizer.v` |
| Double buffering of inputs | Section III-A2, Section V-B | Ping/Pong RAM banks in `smart_data_buffer.v` |
| Weight reuse | Section III-A4, Fig. 8 | Weights stay resident in `weight_memory.v` for every filter tile and every MC sample (replaces the FIFO recirculation) |
| Per-layer control | Section III-A2 (controller) | `layer_desc_table.v` + the controller in `bcnn_top.v` |

---

## 2. Global Configuration & Parameters (`rtl/bcnn_pkg.vh`)

Every RTL file includes `bcnn_pkg.vh` (compiled with `-I rtl`) and exposes each macro as an overridable module `parameter`. The header is guarded by `` `ifndef BCN_PKG_VH ``.

### 2.1 Stage 1 — buffers and geometry

| Macro | Value | Meaning |
|---|---|---|
| `DATA_WIDTH` | 8 | INT8 activations and weights (Section VI-A) |
| `RAM_DEPTH` | 8192 | Words per RAM bank (default; `bcnn_top` has a `RAM_DEPTH` parameter, power of two) |
| `ADDR_WIDTH` | 13 | $\lceil\log_2(\text{RAM\_DEPTH})\rceil$ |
| `PC` | 16 | Channel parallelism |
| `PV` | 1 | Vector parallelism |
| `PF` | 16 | Filter parallelism |
| `DIM_WIDTH` | 16 | Width of H, W |
| `TILE_CNT_WIDTH` | 10 | Width of `C_tiles` (= C/PC) and `F_tiles` (= F/PF) |
| `KERNEL_DIM_WIDTH` | 4 | Width of KH, KW (kernels 1..7 are verified) |
| `STRIDE_WIDTH` | 3 | Width of stride (1..4 verified) |
| `PAD_WIDTH` | 3 | Width of each padding value (top, bottom, left, right) |
| `WEIGHT_DEPTH` / `WEIGHT_ADDR_WIDTH` | 2048 / 11 | Rows of the weight memory; one row holds PC weights for each of the PF banks |
| `BIAS_DEPTH` / `BIAS_ADDR_WIDTH` | 1024 / 10 | Per-filter scale/bias entries |
| `DESC_WIDTH` and `DESC_*` | 160 bits | Layer descriptor layout (field LSBs and widths, see the master top-level section) |
| `FIFO_DEPTH` | 512 | Legacy (the weight FIFOs were removed) |

### 2.2 Stage 2 — Bernoulli sampler

| Macro | Value | Meaning |
|---|---|---|
| `LFSR_WIDTH` | 128 | LFSR length ($N_{reg}$ = 128, Section III-A3) |
| `LFSR_TAP1..4` | 127, 125, 100, 98 | Feedback taps → $x^{128}+x^{126}+x^{101}+x^{99}+1$ |
| `N_LFSR` | 1 | Number of LFSRs ANDed; keep probability $p = 1/2^{N_{lfsr}}$ (1 → 50 %) |
| `SIPO_CNT_WIDTH` | 4 | Default only; the sampler derives it from PF |
| `MASK_FIFO_DEPTH` | 64 | Mask words buffered |
| `MASK_FIFO_ADDR` | 6 | $\log_2(\text{MASK\_FIFO\_DEPTH})$ |

### 2.3 Stage 3 — processing engine

| Macro | Value | Meaning |
|---|---|---|
| `LOG2_PC` | 4 | Default only; modules use `$clog2(PC)` |
| `MULT_OUT_WIDTH` | 16 | INT8 × INT8 product |
| `ADDR_TREE_WIDTH` | 20 | Default only; modules use 16 + `$clog2(PC)` |
| `ACCUM_WIDTH` | 32 | Window accumulator |
| `QUANT_SCALE_WIDTH` | 16 | Signed fixed-point scale |
| `QUANT_SHIFT_WIDTH` | 5 | Right-shift amount (0..31) |
| `QUANT_BIAS_WIDTH` | 32 | Signed bias |

### 2.4 Stage 4 — functional engine

| Macro | Value | Meaning |
|---|---|---|
| `POOL_MODE_WIDTH` | 2 | Pooling mode select |
| `POOL_MODE_BYPASS` / `MAX` / `AVG` | `2'b00` / `2'b01` / `2'b10` | Pooling modes |
| `POOL_WIN_SIZE` | 4 | 2×2 window |
| `POOL_CNT_WIDTH` | 2 | Legacy (the pool counter was removed; the line-buffer pool uses `MAX_POOL_W`) |
| `MAX_POOL_W` | 100 | Widest conv output row that is pooled |
| `SC_DEPTH` | 1250 | Shortcut buffer beats of PF bytes |

### 2.5 Stage 5 — cache & reduction

| Macro | Value | Meaning |
|---|---|---|
| `MAX_SAMPLES` | 100 | Maximum MC samples S |
| `SAMPLE_CNT_WIDTH` | 7 | Holds 0..127 |
| `LAYER_CNT_WIDTH` | 6 | Up to 63 layers |
| `IC_RAM_DEPTH` | 512 | Words (output pixels) cached for layer N−B |
| `IC_ADDR_WIDTH` | 9 | $\log_2(\text{IC\_RAM\_DEPTH})$ |
| `REDUCER_ACCUM_WIDTH` | 24 | Signed running sum of S INT8 samples |
| `VAR_ACCUM_WIDTH` | 32 | Running sum of squares; also the divider iteration count |

### 2.6 UAMH innovations

| Macro | Value | Meaning |
|---|---|---|
| `INT4_WIDTH` | 4 | Packed precision (UMPS); requires `DATA_WIDTH = 2 × INT4_WIDTH` |
| `UMPS_THRESH_WIDTH` | 8 | Width of the UMPS activity threshold τ |
| `UMPS_DEFAULT_THRESH` | `8'sd16` | Default τ (with τ ≥ 7 only the INT4 range test matters) |
| `PRECISION_MODE_INT8` / `INT4` | `1'b0` / `1'b1` | Per-channel precision metadata values |
| `EARLY_EXIT_THRESH_WIDTH` | 16 | Width of the convergence tolerance ε |
| `DEFAULT_EXIT_THRESH` | `16'd4` | Default ε |
| `MIN_SAMPLES_EXIT` | 4 | Warm-up $S_{min}$ before an early exit is allowed |
| `CONV_STABILITY_COUNT` | 2 | Consecutive stable passes K required to exit |
| `UTAG_WIDTH` | 2 | Uncertainty tag width |
| `UTAG_ZERO` / `LOW` / `HIGH` / `PINNED` | `2'b00` / `01` / `10` / `11` | Tag values |
| `UTAG_ZERO_THRESH` | `8'sd4` | Channels with \|value\| ≤ this count as inactive |
| `UTAG_HIGH_COUNT_TH` | `6'd8` | INT8-precision channels needed for `UTAG_HIGH` (the port has `$clog2(PF·PV+1)` bits). It is a run-time input; the system tests use PF/4 |
| `UTAG_CAP_THRESH_PCT` | 80 | IC occupancy (%) at which admission filtering starts |

### 2.7 Parameterization rules and reconfiguration

- **No hard-coded widths.** Ports, buses and constants are written in terms of these macros or module parameters, e.g. `[(PF*PV*DATA_WIDTH)-1:0]`, `{DATA_WIDTH{1'b0}}`. A channel is always sliced as `bus[f*DATA_WIDTH +: DATA_WIDTH]`; its sign bit is `bus[(f+1)*DATA_WIDTH-1]`. An earlier bug used `bus[f*DATA_WIDTH-1 +: DATA_WIDTH]`, which reads bit −1 (X) for channel 0 and misaligns every other channel. That form is banned.
- **Two levels of reconfiguration**, as in the paper (Section V-A):
  - *Hardware parameters* (synthesis time): `PC`, `PF`, `PV`, `N_LFSR`, memory depths. The paper explores $P_C, P_F \in \{8,16,32,64,128\}$ and $P_V \in \{1,4,8,16\}$.
  - *Run-time configuration* (per layer, in the descriptor table): input and output H × W, `C_tiles`, `F_tiles`, KH, KW, stride, four padding values, weight and bias base addresses, shift, `relu_in`, `relu_out`, pool mode, `sc_write`, `sc_add`, `reuse`, `egress`, `prefetch`. Per filter (in the quant parameter memory): scale and bias. Per network: `total_layers_N`, `bayesian_layers_B`, `total_samples_S`.
  - *UAMH configuration* (per inference, latched at `start_inference`): `umps_en`, `umps_thresh`, `utag_en`, `utag_zero_thresh`, `utag_high_count_th`, `early_exit_en`, `early_exit_thresh`, `early_exit_min_samples`.
- **Topologies.** A network is a list of descriptors: convolutions with any kernel 1..7, stride 1..4 and per-side padding, any number of filter and channel tiles, optional ReLU on the input and on the output, a 2×2 max or average pool, and a shortcut that one layer writes and a later layer adds. The verified networks are PULP-DroNet (full 200×200 and a 40×40 version) and a small 5-layer conv net. 3D convolution is not supported any more (see [Section 7](#7-known-limitations--deviations-from-the-paper)).

---

## 3. Module-by-Module Walkthrough

Pipeline latencies quoted below are in clock cycles. "Issue" means the cycle in which a BRAM read address is presented.

### Stage 1 — Memory Subsystem (`rtl/stage1_buffers/`)

#### 3.1.1 `ram_bank.v`

- **Path:** `rtl/stage1_buffers/ram_bank.v`
- **Purpose:** One simple dual-port BRAM bank holding one channel (`DATA_WIDTH` bits) per word.
- **Paper reference:** Section III-A4 "Smart Data Buffer", Fig. 6 (the $P_C \times P_V$ RAM banks).
- **Interface:** Port A write (`we_a`, `addr_a`, `din_a`); Port B read (`re_b`, `addr_b`, `dout_b`); `clk`, `rst_n`.
- **Datapath:** `mem[RAM_DEPTH]` array. The write is synchronous on Port A. The read is synchronous and registered on Port B, so `dout_b` is valid one cycle after `re_b`. `dout_b` has a synchronous reset to 0.
- **Timing notes:** The registered read port is the single cycle of BRAM latency that `smart_data_buffer.v` compensates for (see 3.1.6). Without a reset on the array, synthesis tools infer block RAM.

#### 3.1.2 `data_ingress_engine.v`

- **Path:** `rtl/stage1_buffers/data_ingress_engine.v`
- **Purpose:** DRAM-to-BRAM DMA. It accepts an AXI-stream-style feature stream, one pixel of PC channels per beat, and writes each beat to the next address of the RAM banks.
- **Paper reference:** Section III-A4 (input loaded from off-chip memory and cached in RAM banks before each layer); Section III-B1 and Fig. 7 (data arrangement).
- **Interface:**
  - Inputs: `start_ingress`, geometry (`H`, `W`, `C_tiles`), and the `dram_valid` / `dram_data_in` stream.
  - Outputs: `dram_ready`, `ingress_busy`, `ingress_done`, and the BRAM write bus (`we_a`, `addr_a`, `din_a`).
- **Datapath:**
  - **States:** `STATE_IDLE` → `STATE_WRITE` → `STATE_DONE`.
  - **Order:** the stream comes in channel tile by channel tile; inside a tile, row by row; inside a row, column by column. The address of a beat is its beat number, so $\mathcal{M}(c,h,w) = (c \cdot H + h)\cdot W + w$.
  - **Write data:** `din_a = {PV{dram_data_in}}`, with all `we_a` bits set.
- **Timing notes:** A beat is accepted when `dram_valid && dram_ready`. `ingress_done` is high from the last accepted beat through `STATE_DONE`. The final RAM write lands on the `STATE_DONE` edge, so the data is in BRAM when the controller acts on `ingress_done`.

#### 3.1.3 `read_addr_gen.v`

- **Path:** `rtl/stage1_buffers/read_addr_gen.v`
- **Purpose:** Read Address Generator (RAG). It walks the convolution windows and issues one BRAM read per cycle. With each read it also gives the weight memory address and the filter tile.
- **Paper reference:** Section III-B1, **Algorithm 1** (F/PF, h, w, kh, kw, c/PC loops); Section III-A4.
- **Interface:**
  - Inputs: `start_layer`, `stall`, `H_in`, `W_in`, `C_tiles`, `H_out`, `W_out`, `F_tiles`, `KH`, `KW`, `stride`, `pad_top`, `pad_left`, `w_base`.
  - Outputs: `read_addr`, `re_b`, `pad`, `w_addr`, `f_tile`, `window_done`, `last_window`, `layer_done`.
- **Datapath:**
  - **Loop order** (outermost first): filter tile, output row, output column, kh, kw, channel tile. One input bank serves all F/PF filter tiles, so a layer's input is loaded once.
  - **Input coordinates:** `h_in = h_out·stride − pad_top + kh`, `w_in = w_out·stride − pad_left + kw`, both signed. A tap outside the map sets `pad`, does not read the RAM, and is fed to the PE as zero. Bottom and right padding follow from `H_out`/`W_out`.
  - **Address:** `((c·H_in) + h_in)·W_in + w_in`, the same map as the ingress engine.
  - **Weight address:** `w_base + f_tile·(KH·KW·C_tiles) + step`, where `step` counts the reads of the current window.
- **Timing notes:** every output is registered on the same edge and describes **the same read**. `window_done` pulses on the last read of each window, `last_window` is high during the last window of the layer and `layer_done` pulses with the last read. While `stall` is high no read is issued and the position is kept, so the sequence of reads does not change.

#### 3.1.4 `crossbar_switch.v`

- **Path:** `rtl/stage1_buffers/crossbar_switch.v`
- **Purpose:** Aligns the outputs of the RAM banks into the order the PE expects.
- **Paper reference:** Section III-A4, Fig. 6 ("together with the crossbar and RAG, the RAM banks are able to output $P_C \times P_V$ data in parallel in a sliding window manner").
- **Interface:** `enable`, `raw_bank_data` → `aligned_data` (`PC×PV×DATA_WIDTH` bits).
- **Datapath:** Combinational. Passes `raw_bank_data` when `enable` is high and drives zero otherwise.
- **Timing notes:** With $P_V = 1$ no lane rotation is needed, so the crossbar is an identity router. `enable` is now the **BRAM-latency-delayed** read strobe (`rag_re_b_d1`), so the gate opens in the cycle the data actually leaves the banks. A full $P_V > 1$ sliding-window rotation is not yet implemented (see Section 7).

#### 3.1.5 `tree_fanout.v`

- **Path:** `rtl/stage1_buffers/tree_fanout.v`
- **Purpose:** Replicates the $P_C \times P_V$ data vector $P_F$ times, so all PF filters see the same input window.
- **Paper reference:** Section III-A4, Fig. 6 ("we use the tree-like fan-out … to simply duplicate the outputs by $P_F$ times").
- **Interface:** `data_in` (`PV×PC×DATA_WIDTH`) → `data_out` (`PF×PC×PV×DATA_WIDTH`).
- **Datapath:** A `generate` loop of PF continuous assignments; slice `f` of `data_out` equals `data_in`. It is purely wiring. In a physical build, register stages can be inserted here for timing, as the paper notes.

#### 3.1.6 `smart_data_buffer.v`

- **Path:** `rtl/stage1_buffers/smart_data_buffer.v`
- **Purpose:** Top-level feature-memory subsystem. It integrates the ingress DMA, the RAG, two Ping/Pong sets of `PC×PV` RAM banks, the crossbar and the tree fan-out.
- **Paper reference:** Section III-A4, Fig. 6; double buffering in Section III-A2.
- **Interface:**
  - Select: `ping_pong_sel` (0 = write Ping / read Pong, 1 = write Pong / read Ping).
  - Ingress side: `start_ingress`, its own geometry (`ing_H`, `ing_W`, `ing_C_tiles`), `dram_valid`, `dram_data_in`, `dram_ready`, `ingress_done`, `ingress_busy`.
  - Compute side: `start_compute`, the RAG geometry, `w_base`, `relu_in`; outputs `re_b_valid`, `window_done`, `read_issue`, `w_addr`, `f_tile`, `last_window`, `layer_done`, `pe_data_out`.
- **Datapath:**
  - The ingress engine writes one bank set while the RAG reads the other. Because the ingress has its own geometry, the next layer can be loaded while the current one computes (prefetch, see the master top-level section).
  - `pad` is delayed with the BRAM read and turns the read data into zeros. With `relu_in` set, negative values are clamped to zero on the way to the PE (the pre-activation ReLU of a residual block).
- **Timing notes:** `re_b_valid` and `window_done` are delayed one cycle so they line up with the BRAM data. `read_issue`, `w_addr`, `f_tile`, `last_window` and `layer_done` are aligned with the read request; the weight memory has the same one-cycle read latency as the data banks, so both reach the PE together.

#### 3.1.7 `weight_memory.v`

- **Path:** `rtl/stage1_buffers/weight_memory.v`
- **Purpose:** Resident weights of every layer. It replaces the weight FIFOs and their recirculation.
- **Paper reference:** Section III-A4, Fig. 8 (weights are reused for every input window).
- **Interface:** write port `wr_en`, `wr_bank`, `wr_addr`, `wr_data` (PC bytes of one filter); read port `rd_en`, `rd_addr` → `rd_data` (`PF×PC×DATA_WIDTH`, registered).
- **Datapath:** PF banks (one per filter of a tile), each `WEIGHT_DEPTH` rows of PC bytes, placed in UltraRAM (`ram_style = "ultra"`). Row `w_base + f_tile·KH·KW·C_tiles + (kh·KW + kw)·C_tiles + c` of bank f holds the PC weights of filter `f_tile·PF + f` for that tap and channel tile. The read and write ports are independent, so the host may write the weights of a later layer while a layer computes.
- **Timing notes:** 1-cycle registered read, the same as the data banks.

#### 3.1.8 `layer_desc_table.v`

- **Path:** `rtl/layer_desc_table.v`
- **Purpose:** On-chip table of layer descriptors (`2^LAYER_CNT_WIDTH` entries of `DESC_WIDTH` = 160 bits).
- **Interface:** synchronous write port (`wr_en`, `wr_addr`, `wr_data`); two asynchronous read ports. Port A reads the current layer, port B reads the next layer (for prefetch).
- **Notes:** the field layout is defined by the `DESC_*` macros in `bcnn_pkg.vh` and packed by `pack_desc()` in `scripts/dronet_golden.py`. Entry 0 is unused; layers are numbered 1..N.

### Stage 2 — Bernoulli Sampler (`rtl/stage2_sampler/`)

#### 3.2.1 `lfsr_128bit.v`

- **Path:** `rtl/stage2_sampler/lfsr_128bit.v`
- **Purpose:** 128-bit, 4-tap Fibonacci LFSR producing one pseudo-random bit per enabled cycle.
- **Paper reference:** Section III-A3, Fig. 5 ("4-tap LFSR … $S_{max} = 2^{N_{reg}}-1$ … $N_{reg}$ = 128").
- **Interface:** `en`, `load_seed`, `seed_in` → `lfsr_bit_out`, `lfsr_state_out`.
- **Datapath:**
  - **Feedback:** `feedback = r_state[TAP1] ^ r_state[TAP2] ^ r_state[TAP3] ^ r_state[TAP4]`, using taps 127/125/100/98, i.e. $x^{128}+x^{126}+x^{101}+x^{99}+1$.
  - **Shift:** the state shifts left with the feedback entering bit 0. The output bit is the MSB, `r_state[127]`.
  - **Reset:** the state resets to `DEFAULT_SEED = 128'hACE1_BEEF_CAFE_1234_5678_9ABC_DEF0_1357`.
  - **Seed load:** `load_seed` loads `seed_in`. An all-zero seed is replaced by `DEFAULT_SEED`, because a zero state would lock up the LFSR.
- **Notes:** The tap positions in Fig. 5 (R120–R127) differ from the polynomial used here; the comment in `bcnn_pkg.vh` records the paper's alternative. Because the output is the MSB of a left-shifting register, the first 128 output bits are the seed itself. To avoid that, `bernoulli_sampler.v` now runs the LFSR for 128 cycles after reset and after every seed load before any mask bit is used (D14, see 3.2.4).

#### 3.2.2 `sipo_shift_reg.v`

- **Path:** `rtl/stage2_sampler/sipo_shift_reg.v`
- **Purpose:** Serial-in, parallel-out converter that turns the 1-bit Bernoulli stream into PF-bit mask words.
- **Paper reference:** Section III-A3 ("we design a serial-in-parallel-out (SIPO) module … to expand the output bitwidth to $P_F$-bits").
- **Interface:** `shift_en`, `bit_in` → `parallel_mask` (PF bits), `word_valid`.
- **Datapath:** `shift_reg <= {shift_reg[PF-2:0], bit_in}`. A `bit_cnt` counts PF shifts; on the PF-th shift, `parallel_mask` captures the full word (the first bit ends up at the MSB) and `word_valid` pulses for one cycle. One mask word is produced every PF enabled cycles.

#### 3.2.3 `mask_fifo.v`

- **Path:** `rtl/stage2_sampler/mask_fifo.v`
- **Purpose:** Buffers mask words between the sampler and the dropout engines.
- **Paper reference:** Section III-A3 ("a FIFO buffer is placed at the end of the Bernoulli sampler to cache generated Bernoulli random variables and pop out the mask when required"); Section IV-A.
- **Interface:** `push`, `din`, `full`; `pop`, `dout`, `empty`, `occupancy`.
- **Datapath:** Circular buffer with an `ADDR_WIDTH+1`-bit count.
- **Timing notes:** **First-word fall-through (FWFT):** `dout = empty ? 0 : mem[rd_ptr]` is combinational, so the head word is visible *before* it is popped. A consumer must read `dout` and pop in the same cycle; a pop advances to the next word on the following edge. When the FIFO is empty, `dout` reads as all zeros. That is why consumers must check `!empty` (exported as `mask_valid`) before using `dout`: an unchecked read would look like "drop every filter".

#### 3.2.4 `bernoulli_sampler.v`

- **Path:** `rtl/stage2_sampler/bernoulli_sampler.v`
- **Purpose:** Top level of Stage 2 (Fig. 5): $N_{lfsr}$ LFSRs → bit-wise AND → SIPO → FIFO.
- **Paper reference:** Section III-A3, Fig. 5, Table I ($N_{lfsr}$, $p$); Section IV-A (overlapping).
- **Interface:**
  - Inputs: `sampler_en`, `load_seed`, `seed_in`, `mask_pop`.
  - Outputs: `mask_out` (PF bits), `mask_valid`, `mask_empty`, `mask_full`, `mask_count`.
- **Datapath:**
  - **LFSRs:** `N_LFSR` instances, each seeded with `seed_in ^ i` so they decorrelate.
  - **Keep probability:** `bernoulli_bit = &lfsr_bits`, so the keep probability is $p = 1/2^{N_{lfsr}}$. The paper allows $N_{lfsr}$ from 1 to 5, giving a minimum $p = 1/2^5$.
  - **Warm-up (D14):** after reset and after each `load_seed`, the LFSRs step `LFSR_WIDTH` times before the SIPO takes any bit, so no mask contains the seed itself. A seed load also flushes the SIPO and the FIFO. `sampler_ready` goes high when the warm-up is over.
  - **Back-pressure:** the LFSRs and the SIPO advance only when `sampler_en && !mask_full`, so sampling stalls instead of overflowing.
  - **Valid:** `mask_valid = !mask_empty`.
- **Notes:** A mask bit of 1 means **keep** the filter; 0 means drop it. In `bcnn_top.v` the sampler is permanently enabled, which keeps the FIFO ahead of the computation as in Fig. 10.

---

### Stage 3 — Processing Engine (`rtl/stage3_pe_array/`)

#### 3.3.1 `multiplier_array.v`

- **Path:** `rtl/stage3_pe_array/multiplier_array.v`
- **Purpose:** PC parallel signed INT8 × INT8 multipliers.
- **Paper reference:** Section III-A2 ("a MAC unit with $P_C$ multipliers"); Section V-B (DSP model $DSP = P_C P_F P_V / 2$).
- **Interface:** `clk`, `data_vec`, `weight_vec` (`PC×DATA_WIDTH`) → `prod_vec` (`PC×MULT_OUT_WIDTH`).
- **Datapath:** One registered 16-bit signed product per lane. `use_dsp` keeps each multiplier in a DSP block, and the product register is the DSP's own output register (no reset, because the DSP has no asynchronous one). **Latency: 1 cycle.**
- **Notes:** The paper packs two 8-bit multipliers into one DSP block, which is where the "/2" in its model comes from. This RTL uses one DSP per multiplier. Packing two into one is a possible later optimization.

#### 3.3.2 `adder_tree.v`

- **Path:** `rtl/stage3_pe_array/adder_tree.v`
- **Purpose:** Binary reduction of the PC products to a single partial sum.
- **Paper reference:** Section III-A2 ("followed by a $\log_2 P_C$-level adder tree").
- **Interface:** `prod_vec` → `sum_out` (`16 + $clog2(PC)` bits, signed).
- **Datapath (D4):** a generic heap-ordered tree. PC is padded with zeros to the next power of two P2; leaf i sits at node P2−1+i and node n = node 2n+1 + node 2n+2. It works for any PC (3, 8, 16, 20, 32 and 64 are tested) and is still combinational; the MAC register follows it. `use_dsp = "no"` keeps it in LUTs: inside the DSPs it would become one chain of PC additions, which is too slow for 100 MHz.

#### 3.3.3 `mac_unit.v`

- **Path:** `rtl/stage3_pe_array/mac_unit.v`
- **Purpose:** Multiplier array + adder tree with a registered output.
- **Paper reference:** Section III-A2, Fig. 4 ("MAC (PC)").
- **Interface:** `valid_in`, `data_vec`, `weight_vec` → `sum_out`, `valid_out`.
- **Datapath:** Registered products, then the combinational adder tree and a sum register. **Latency: 2 cycles.**

#### 3.3.4 `accumulator_32bit.v`

- **Path:** `rtl/stage3_pe_array/accumulator_32bit.v`
- **Purpose:** Accumulates partial sums across the receptive field (the c/PC, kw, kh and kl loops of Algorithm 1).
- **Paper reference:** Section III-A2 ("an adder tree and an accumulator"); Section III-B1 (channel and kernel loops computed right after the innermost loop).
- **Interface:** `valid_in`, `window_done`, `sum_in` → `accum_out` (32-bit), `accum_valid`.
- **Datapath:** While `valid_in && !window_done`, `running_sum += sum_in`. When `valid_in && window_done`, it outputs `running_sum + sum_in`, pulses `accum_valid`, and clears `running_sum` for the next window. **Latency: 1 cycle** after the closing partial sum.

#### 3.3.5 `linear_quantizer.v`

- **Path:** `rtl/stage3_pe_array/linear_quantizer.v`
- **Purpose:** Maps the 32-bit accumulator back to INT8 for the next layer.
- **Paper reference:** Section III-A2 ("a quantization (Quant) module … to map the accumulated 32-bit results back to 8-bit integers"); Section VI-A (8-bit linear quantization [54]).
- **Interface:** `valid_in`, `accum_in`, `quant_scale` (signed 16), `quant_shift` (5), `quant_bias` (signed 32) → `quant_out`, `valid_out`.
- **Datapath:** In `ACCUM_WIDTH + QUANT_SCALE_WIDTH` = 48-bit precision it computes $y = (acc \cdot scale + (bias \ll shift)) \ggg shift$, then saturates to $[-128, +127]$. **Latency: 1 cycle.**

#### 3.3.6 `relu_unit.v`

- **Path:** `rtl/stage3_pe_array/relu_unit.v`
- **Purpose:** ReLU that can be bypassed.
- **Paper reference:** Section III-A2 ("each PU followed by a ReLU unit which can be optionally bypassed").
- **Interface:** `relu_en`, `data_in` → `data_out`.
- **Datapath:** Registered. Outputs 0 if `relu_en` is set and the sign bit is 1; otherwise passes the value through. **Latency: 1 cycle.** The unit has no valid output of its own (see 3.3.7).

#### 3.3.7 `processing_unit.v`

- **Path:** `rtl/stage3_pe_array/processing_unit.v`
- **Purpose:** Pipeline for one output filter: MAC → accumulator → quantizer → ReLU.
- **Paper reference:** Section III-A2, Fig. 4 (PU).
- **Interface:** `valid_in`, `window_done`, `relu_en`, `data_vec`, `weight_vec`, quantization parameters → `feature_out`, `feature_valid`.
- **Datapath / timing:**
  - `window_done` is delayed two cycles (`window_done_d2`) to match the MAC latency.
  - Total latency from input valid to `feature_valid` is **5 cycles** (MAC 2 + ACC 1 + QUANT 1 + RELU 1).
- **Fix:** `feature_valid` used to be the quantizer's valid, while `feature_out` comes out of the extra ReLU register. Every output pixel was therefore labelled valid one cycle early, i.e. paired with the previous pixel's value. A `relu_valid` register now delays the valid to match the ReLU output.

#### 3.3.8 `processing_engine.v`

- **Path:** `rtl/stage3_pe_array/processing_engine.v`
- **Purpose:** PF parallel PUs, one per output filter.
- **Paper reference:** Section III-A2, Fig. 4 ("In PE, there are … processing units (PUs)"); filter parallelism $P_F$.
- **Interface:** `valid_in`, `window_done`, `relu_en`, `pe_data_in` and `pe_weight_in` (`PF×PV×PC×DATA_WIDTH`), quantization parameters → `pe_features_out` (`PF×PV×DATA_WIDTH`), `features_valid`.
- **Datapath:** PU `f` takes data slice `f` (the identical fanned-out copy) and weight slice `f` (filter f's PC weights). Its output byte becomes channel `f` of `pe_features_out`. All PUs run in lock-step, so `features_valid` is taken from PU 0.
- **Per-filter scale and bias:** `quant_scale` and `quant_bias` are now vectors (`PF×QUANT_SCALE_WIDTH`, `PF×QUANT_BIAS_WIDTH`); PU f uses slice f. The shift stays one value per layer.

#### 3.3.9 `quant_param_memory.v`

- **Path:** `rtl/stage3_pe_array/quant_param_memory.v`
- **Purpose:** Per-filter requantization parameters (folded batch norm): one {scale, bias} entry per output filter of every layer.
- **Interface:** write `wr_en`, `wr_addr`, `wr_scale`, `wr_bias`; read `rd_en`, `rd_row` → `scale_vec`, `bias_vec` (registered).
- **Datapath:** PF banks; entry e lives in bank e mod PF, row e / PF. One row read gives the parameters of one filter tile. In `bcnn_top.v` the row is `b_base/PF + f_tile`, with `f_tile` delayed so the parameters arrive with the accumulator result.

---

### Stage 4 — Functional & Dropout Engine (`rtl/stage4_functional/`)

#### 3.4.1 `sc_addition_unit.v`

- **Path:** `rtl/stage4_functional/sc_addition_unit.v`
- **Purpose:** ResNet shortcut addition, $Out = Conv(X) + X$.
- **Paper reference:** Section III-B2, Fig. 9 (2D/3D SC addition using the SC buffer); Section III-A2 (functional engine).
- **Interface:** `valid_in`, `sc_en`, `conv_features_in`, `sc_features_in` → `sc_features_out`, `valid_out`.
- **Datapath:** Combinational, per channel. A (DATA_WIDTH+1)-bit signed sum is clamped to [−128, +127]. If `sc_en = 0`, the convolution value passes through. **Latency: 0 cycles** (`valid_out = valid_in`).
- **Notes:** The operand X comes from `sc_buffer.v` (3.4.5), filled by the shortcut layer of the same block.

#### 3.4.2 `pooling_unit_2d.v`

- **Path:** `rtl/stage4_functional/pooling_unit_2d.v`
- **Purpose:** 2×2 stride-2 max pooling, average pooling, or bypass across all PF×PV channels, on a map that arrives in raster order.
- **Paper reference:** Section II-A, Fig. 3(a); Section III-B3.
- **Interface:** `valid_in`, `layer_start`, `pool_mode`, `pool_width` (width of the conv output row), `features_in` → `pooled_features`, `valid_out`. Parameter `MAX_POOL_W` is the widest row that can be pooled.
- **Datapath (line buffer):**
  - A column counter and an odd-row flag follow the raster position; `layer_start` resets them.
  - On even rows, each pair of pixels (columns 2k, 2k+1) is reduced to one value (max, or a 9-bit sum) and stored in `line_buf[k]`. The buffer holds `MAX_POOL_W/2` entries.
  - On odd rows, the pair is combined with `line_buf[k]` and one pooled pixel is output: the max of both, or `(p + q) >>> 2` (floor of the average).
  - Filter tiles come one after another in (f_tile, h, w) order. Each tile has an even number of rows, so the raster position simply continues across tiles.
  - **Latency:** 1 cycle. Gaps in `valid_in` are allowed.
- **Before:** four *consecutive* pixels formed one window, which is a true 2×2 window only when the map is 2 pixels wide.

#### 3.4.3 `dropout_engine.v`

- **Path:** `rtl/stage4_functional/dropout_engine.v`
- **Purpose:** Applies the MCD mask: $O = Y \odot M$.
- **Paper reference:** Section II-B1, **Eq. 2** (a *filter-wise* mask $M_i \in \mathbb{R}^{F_i}$ applied to the output feature map $Y_i$); Section III-A2 ("the DE … creates a mask to randomly drop intermediate output filters"); Section III-A3 ("up to $P_F$ dropout masks in each dropout engine").
- **Interface:**
  - Inputs: `valid_in`, `mcd_en`, `features_in`, `mask_in`, `mask_valid`, `mask_load`.
  - Outputs: `mask_pop`, `masked_features`, `valid_out`.
- **Datapath:**
  - **Pop:** `mask_pop = mask_load && mcd_en && mask_valid` is combinational and fires in the same cycle as `mask_load`. Because the Stage 2 FIFO is FWFT, `mask_in` is the word being consumed.
  - **Latch:** `mask_reg` latches that word and holds it until the next `mask_load`. It resets to all ones (keep everything).
  - **Same-cycle load:** `active_mask = mask_pop ? mask_in : mask_reg`, so a mask loaded in the same cycle as the first pixel applies to that pixel.
  - **Apply:** when `mcd_en` is set, channel `f` is zeroed if `active_mask[f % PF] == 0`. When `mcd_en` is clear, features pass through and no mask is consumed. **Latency: 1 cycle.**
- **Fix (filter-wise latching):** The original engine popped a new mask for **every output pixel**, through a registered `mask_pop` that fired one cycle late. That gave every spatial position its own mask, which contradicts the filter-wise $M_i$ of Eq. 2, and back-to-back pixels could reuse a stale head word. The engine now consumes exactly one mask per `mask_load`: one per PF-filter tile per Monte Carlo sample.

#### 3.4.4 `functional_engine.v`

- **Path:** `rtl/stage4_functional/functional_engine.v`
- **Purpose:** Top level of Stage 4: SC addition → pooling → dropout.
- **Paper reference:** Section III-A2, Fig. 4 (functional engine and dropout engine).
- **Interface:**
  - Inputs: `valid_in`, `sc_en`, `pool_mode`, `layer_start`, `pool_width`, `mcd_en`, `conv_features_in`, `sc_features_in`, `mask_in`, `mask_valid`, `mask_load` (pulsed with the first pixel of each filter tile).
  - Outputs: `mask_pop`, `stage4_features_out`, `stage4_valid_out`, **`premask_features_out`, `premask_valid_out`**.
- **Datapath:** `sc_addition_unit` (0 cycles) → `pooling_unit_2d` (1 cycle) → `dropout_engine` (1 cycle). **Total latency: 2 cycles.**
- **Pre-dropout tap:** `premask_features_out` / `premask_valid_out` expose the pooling output *before* the mask. IC must cache the unmasked layer N−B output so that every later sample can apply its own fresh mask (Section IV-B: "the final result of the second MC sample can be obtained by applying MCD on the cached data"). Caching the masked output would freeze sample 1's mask into every sample.

#### 3.4.5 `sc_buffer.v`

- **Path:** `rtl/stage4_functional/sc_buffer.v`
- **Purpose:** On-chip shortcut (SC) buffer (D7). The 1×1 shortcut layer of a residual block writes its output here (`sc_write` in its descriptor); the last 3×3 layer of the block reads it back and adds it (`sc_add`). The shortcut never goes through DRAM.
- **Paper reference:** Section III-B2, Fig. 9.
- **Interface:** `wr_restart`, `wr_en`, `wr_data`; `rd_restart`, `rd_next` → `rd_data` (first-word fall-through); `wr_count`, `overflow` (sticky). Parameter `SC_DEPTH` (beats of PF×PV bytes).
- **Datapath:** a simple sequential memory. Both layers produce their outputs in the same (f_tile, h, w) order, so beat k of one is added to beat k of the other. DroNet needs 25·25·32 bytes, which is 1250 beats at PF = 16. In `bcnn_top.v`, `rd_next` is the PE output valid of the adding layer, so the operand is ready in the same cycle as the conv value.

---

### Stage 5 — Cache & Reduction Engine (`rtl/stage5_cache_reduction/`)

#### 3.5.1 `ic_buffer.v`

- **Path:** `rtl/stage5_cache_reduction/ic_buffer.v`
- **Purpose:** On-chip cache holding the **unmasked** output of layer N−B, captured during sample 1. Lines can have variable length, so that UMPS-compressed pixels really do take less memory.
- **Paper reference:** Section IV-B, Fig. 11(c) (intermediate results cached directly in on-chip memory, unlike the off-chip caching of earlier work).
- **Interface:**
  - Control: `clear` (inference start) and `rd_rewind` (layer boundary).
  - Write side: `wr_en`, `wr_data`, `wr_len` (bytes), `wr_mask` (UMPS precision metadata), `wr_u_tag`.
  - Read side: `rd_en`, `rd_data`, `rd_mask`, `rd_u_tag`, `rd_valid`.
  - Occupancy: `line_count`, `byte_count`, `full`.
- **Datapath:**
  - **Storage:** `PF×PV` byte-wide RAM lanes (`GEN_LANE[k].bank`) of `IC_RAM_DEPTH` rows, addressed as one byte stream. Byte address A lives in lane A mod (PF×PV), row A / (PF×PV).
  - **Back-to-back lines:** lines are appended at a byte write pointer, so a line can span two rows. Every lane still sees one row per cycle, so each lane maps onto its own block RAM. A rotator moves line byte j to lane (start + j) mod PF×PV on write, and back on read.
  - **Per-line side arrays**, sized 2 × `IC_RAM_DEPTH` (the most half-size lines that fit):
    - the length, read asynchronously because it is needed to find the next line's start address;
    - one precision bit per channel pair, read synchronously with the data;
    - the 2-bit U-tag, read synchronously with the data.
  - **Order:** lines are read back in the order they were written. The read is registered, so data appears 1 cycle after `rd_en`.
  - **Full:** `full` asserts when another full-length line would not fit, or when the line arrays are full.
- **Baseline equivalence:** with full-length (64-byte) lines, every line starts on a row boundary and the buffer behaves exactly like the original one-pixel-per-row cache.
- **Simulation view:** a simulation-only array `mem[row]` (excluded under `` `ifdef SYNTHESIS ``) mirrors the lanes row by row, so testbenches can inspect the cache contents.

#### 3.5.2 `mc_sample_controller.v`

- **Path:** `rtl/stage5_cache_reduction/mc_sample_controller.v`
- **Purpose:** Tracks the current layer $l \in [1,N]$ and sample $s \in [1,S]$, and derives the routing flags. It also implements the early-exit hold-and-decide step (Innovation 2).
- **Paper reference:** Section II-B2 (partial Bayesian: the last B layers are Bayesian, the first N−B are a feature extractor); Section IV-B, Fig. 11; Section IV-A, Fig. 10 (layer-by-layer, sample-by-sample execution).
- **Interface:**
  - Inputs: `start_inference`, `layer_done`, and the configuration `total_layers_N`, `bayesian_layers_B`, `total_samples_S`.
  - Early-exit inputs: `early_exit_en`, `eval_done`, `early_exit_trigger`.
  - Progress outputs: `sample_idx`, `layer_idx`, `num_samples`, `busy`, `run_start`.
  - Routing outputs: `ic_write_en`, `ic_read_en`, `bypass_feature_extractor`, `mcd_en`, `is_final_layer`, `inference_done`.
  - Early-exit outputs: `early_exit_active`, `eval_pending`, `samples_executed`, `early_exit_triggered`.
- **Datapath:**
  - **Start:** on `run_start` (`start_inference && !busy && N≠0`) it latches N and B (B clamped to N), and S. S becomes 1 if S = 0 or B = 0, since a non-Bayesian network gives identical passes. It also latches `early_exit_en`.
  - **Layer advance:** on each `layer_done`, if the current layer is not N it increments the layer.
  - **Sample advance:** otherwise, if this was not the last sample, it increments the sample and **jumps to layer N−B+1**. With early exit active, it first raises `eval_pending` and holds the current sample until `eval_done`. It then either finishes early (`early_exit_trigger`) or advances.
  - **Finish:** otherwise it goes idle and pulses `inference_done`.
  - `samples_executed` is updated each time layer N completes, so it ends as $s_{actual}$.
  - Flag equations (`det = N−B`):
    - `ic_write_en = busy && layer == det && sample == 1`
    - `bypass_feature_extractor = busy && sample > 1 && det ≠ 0`
    - `ic_read_en = bypass_feature_extractor && layer == det + 1`
    - `mcd_en = busy && B ≠ 0 && det ≤ layer < N`, i.e. MCD on the outputs of layers N−B..N−1, which are the inputs of the B Bayesian layers
    - `is_final_layer = busy && layer == N`
    - `input_masked = busy && B ≠ 0 && layer > det`: the input of this layer was dropped out, so the requantizer rescales it (D13, see the master top-level section)
  - **Savings:** total layer executions are $N + (S-1)\cdot B = (N-B) + B\cdot S$ instead of $N \cdot S$. With early exit, S is replaced by $s_{actual}$.

#### 3.5.3 `output_reducer.v`

- **Path:** `rtl/stage5_cache_reduction/output_reducer.v`
- **Purpose:** Reduces the final-layer output vectors of the Monte Carlo samples into a predictive mean and a per-channel variance. It hosts the `convergence_monitor` for early exit.
- **Paper reference:** Section II-B, **Eq. 1** ($p(D) \approx \frac{1}{S}\sum_{s=1}^{S} p(D\mid w_s)$); Section VI-A (uncertainty and confidence metrics).
- **Interface:**
  - Inputs: `clear`, `sample_valid`, `sample_in`, `sample_idx`, `total_samples_S`.
  - Early-exit inputs: `early_exit_en`, `early_exit_thresh`, `early_exit_min_samples`.
  - Outputs: `mean_prediction` (`PF×PV×DATA_WIDTH`), `uncertainty_score` (`PF×PV×VAR_OUT_WIDTH`, where `VAR_OUT_WIDTH = 2·DATA_WIDTH`), `reduction_done`.
  - Early-exit outputs: `sample_decided`, `early_exit_trigger` (both levels), `variance_delta`.
- **Datapath:**
  - **States:** `RED_ACCUM` → `RED_LOAD` → `RED_DIV` → `RED_FINAL` → `RED_DONE`. Early exit adds `RED_EVAL` → `RED_DECIDE`.
  - **Accumulate:** per channel, `sum += x` (24-bit signed) and `sum_sq += x²` (32-bit).
  - **When to divide:**
    - Baseline: only when the vector of sample S arrives.
    - Early exit: after **every** sample, dividing by the number of samples s seen so far, so the running statistics are always exact.
  - **Division:** each channel has two bit-serial restoring dividers sharing the divisor. They run for `VAR_ACCUM_WIDTH` = 32 cycles, which avoids PF×PV wide combinational dividers. The mean divides the magnitude and the sign is restored afterwards.
  - **Results:** $\text{Mean} = \operatorname{trunc}(\sum x / s)$ and $\text{Var} = \lfloor \sum x^2 / s \rfloor - \text{Mean}^2$.
  - **Early-exit decision:** for s < S, `RED_EVAL` hands the running variance to the monitor and `RED_DECIDE` reads its verdict. "Converged" finalizes the results with $s_{actual} = s$; otherwise accumulation continues. Sample S always finalizes directly.
  - `reduction_done` is set and held until the next `clear`.
- **Precision:** Truncating the mean toward zero guarantees $\text{Mean}^2 \le \lfloor\sum x^2/s\rfloor$, so the variance is never negative. The result is integer-precision; for example, samples {1, 2} give a variance of 1, not 0.25. The variance of INT8 data is at most $2^{14}$, so 16 bits are enough.
- **Uncertainty metric:** The paper evaluates uncertainty with predictive entropy (aPE) and ECE on softmax outputs computed in software. The variance here is a hardware-friendly proxy computed directly on the INT8 logits.
- **Assumption:** each sample contributes exactly one vector, i.e. the final layer outputs one logit vector per sample.

#### 3.5.4 `cache_reduction_engine.v`

- **Path:** `rtl/stage5_cache_reduction/cache_reduction_engine.v`
- **Purpose:** Top level of Stage 5. It integrates the controller, the IC buffer with its write and replay paths, the reducer, and the three UAMH innovations.
- **Paper reference:** Section IV-B, Fig. 11(c); Eq. 1.
- **Interface:**
  - Stage 4 inputs: `premask_features_in` / `premask_valid_in` (cached) and `stage4_features_in` / `stage4_valid_in` (reduced).
  - Replay interface: `ic_rd_req`, `replay_mask_load`, `mask_in`, `mask_valid`, `replay_mask_pop`, `replay_features`, `replay_valid`, `ic_word_count` (lines), `ic_byte_count`, `ic_full`.
  - UAMH control, spill path and telemetry ([Section 4](#4-uamh-innovations-rtluamh)).
  - Outputs: the controller flags and the reduction results.
- **Datapath:**
  - **Mode latch:** `umps_on` and `utag_on` are latched at `run_start`, so every line is decoded and replayed the way it was written.
  - **Write path:**
    - Baseline: `ic_write_en && premask_valid_in` writes the full 64-byte line directly.
    - When UMPS or U-Tagging is on: the line goes through `variance_analyzer` → `umps_packer` / `uncertainty_tagger` (2 cycles), and `u_tag_manager` decides whether to admit it.
  - **Pointers** now live inside `ic_buffer`. Write pointers reset on `run_start`; read pointers reset on `run_start` and on every `layer_done`, so every replay starts at the first line.
  - **Read path:**
    - Baseline: `ic_read_en && ic_rd_req` reads the next line.
    - UMPS: `umps_unpacker` adds 1 cycle.
    - U-Tagging: a sequencer walks the line directory and merges IC lines with lines returned from DRAM, in their original order.
  - **Replay dropout:** a second instance of `dropout_engine` (`u_replay_dropout`) sits on the replay stream, with `mcd_en = ic_read_en`. The cached map has C/PC channel tiles of `replay_tile_lines` (= H × W) lines each, and a fresh mask is popped on the first line of every tile (D8). Baseline replay latency is 2 cycles: BRAM 1 + dropout 1.
  - **Directory size:** the U-Tagging line directory has `DIR_DEPTH` entries (default `RAM_DEPTH`; `bcnn_top` passes its own `RAM_DEPTH`).
  - **Reducer feed:** the reducer receives Stage 4 output when `is_final_layer && stage4_valid_in`, and is cleared on `run_start`.

---

### Master Top-Level (`rtl/bcnn_top.v`)

- **Path:** `rtl/bcnn_top.v`
- **Purpose:** Chip-level integration of Stages 1–5 together with the layer-level **Controller** of Fig. 4. The controller runs every layer from its descriptor.
- **Paper reference:** Section III-A1, Fig. 4; Section III-A2 (layer-by-layer execution on one NNE); Section IV-A (overlapped sampling); Section IV-B (IC).
- **Parameters:** `PC`, `PF`, `PV`, `RAM_DEPTH` (power of two), `WEIGHT_DEPTH`, `BIAS_DEPTH`, `IC_RAM_DEPTH` / `IC_ADDR_WIDTH`, `SC_DEPTH`, `MAX_POOL_W` and the package widths.
- **Interface:**
  - Control: `start_inference`, `busy`, `inference_done`; network `total_layers_N`, `bayesian_layers_B`, `total_samples_S`.
  - Host loading: `desc_wr_*` (descriptor table), `weight_wr_*` (weight memory, one bank and PC bytes per beat), `qparam_wr_*` (per-filter scale and bias).
  - Weights-ready handshake: `wready_set`, `wready_layer`, `wready_clear`.
  - Data: `dram_data_valid/ready/in` (input stream of PC bytes per beat; also the spill return path in replay layers).
  - Sampler: `load_seed`, `seed_in`, `sampler_ready`.
  - Results: `mean_prediction`, `uncertainty_score`, `reduction_done`.
  - Egress and status: `layer_features_out`, `layer_features_valid` (only for layers with `egress` set), `egress_stall` (input: pause compute because the receiver is nearly full; up to 16 beats may still follow), `layer_done`, `current_layer`, `current_sample`, `sc_overflow`.
  - Counters: `perf_valid`, `perf_layer`, `perf_ingress_cycles`, `perf_compute_cycles`, `perf_stall_cycles`, `perf_prefetch_cycles`.
  - UAMH control and telemetry: unchanged (UMPS, U-Tagging, early exit, spill egress, `eval_pending`).

**Layer descriptor (160 bits, field LSBs in `bcnn_pkg.vh`):**

| Field | Bits | Meaning |
|---|---|---|
| `H_IN`, `W_IN` | 16 + 16 | Input map size (as stored in the data bank) |
| `H_OUT`, `W_OUT` | 16 + 16 | Conv output size (before pooling) |
| `C_TILES`, `F_TILES` | 10 + 10 | C/PC and F/PF |
| `KH`, `KW` | 4 + 4 | Kernel size |
| `STRIDE` | 3 | Stride |
| `PAD_T`, `PAD_B`, `PAD_L`, `PAD_R` | 4 × 3 | Zero padding per side |
| `W_BASE`, `B_BASE` | 16 + 16 | First weight row; first scale/bias entry (multiple of PF) |
| `SHIFT` | 5 | Requantizer shift |
| `RELU_IN`, `RELU_OUT` | 1 + 1 | ReLU on the input (pre-activation) and on the output |
| `POOL` | 2 | Bypass / max / avg |
| `SC_WRITE`, `SC_ADD` | 1 + 1 | Store this layer's output in the SC buffer / add the SC buffer to it |
| `REUSE` | 1 | Read the same input bank as the previous layer (no ingress) |
| `EGRESS` | 1 | Send this layer's output on `layer_features_out` |
| `PREFETCH` | 1 | This layer's input may be loaded while the previous layer computes |

**Controller FSM (one pass per layer):**

| State | Action |
|---|---|
| `S_IDLE` | Wait for `start_inference` (Stage 5 latches the configuration on the same edge). |
| `S_LAYER` | If Stage 5 is no longer busy → `S_IDLE`. Wait while an early-exit decision is pending. For an IC replay layer, also wait until the mask FIFO holds one mask per channel tile. Then latch the descriptor of `layer_idx` into `cur`. If this layer was already prefetched → `S_INGRESS` (only waits for it to finish). If `REUSE` (and not a replay) → `S_ARM`. Otherwise start the ingress (from DRAM, or from the IC for a replay) → `S_INGRESS`. |
| `S_INGRESS` | Wait for the ingress to finish. |
| `S_ARM` | Wait for the layer's weights-ready flag and, for an MCD layer, for one mask per filter tile in the FIFO (capped at the FIFO size). Toggle `ping_pong_sel` unless the layer reuses the previous bank, then pulse `start_compute`. |
| `S_COMPUTE` | In the first cycle, if the next layer has `PREFETCH` set (and is not `REUSE`, this layer is not N and not a replay), start its ingress into the free bank. Wait for the RAG `layer_done`. |
| `S_DRAIN` | Wait `PIPE_DRAIN = PIPE_LATENCY + 4 = 12` cycles so the last window leaves Stage 4/5, then pulse `layer_done`. |
| `S_ADVANCE` | Stage 5 advances its layer/sample on this edge → `S_LAYER`. |

**Internal routing:**

1. **Ingress source.** `src_replay = 0`: Stage 1 ingests `dram_data_in`. `src_replay = 1` (layer N−B+1 of samples 2..S): Stage 1 ingests `replay_features` and its `dram_ready` becomes `ic_rd_req`. During a replay layer `dram_data_ready` only carries Stage 5's `spill_req`.
2. **Weights and per-filter parameters.** The RAG gives `w_addr` with every read; the weight memory answers in the same cycle as the data bank. The filter tile is delayed three cycles and selects the quant-parameter row `b_base/PF + f_tile`, so scale and bias reach the quantizer with the accumulator result.
3. **Dropout rescale (D13).** On a layer whose input was masked (`input_masked`, i.e. the layers after N−B), the requantizer uses `shift − N_LFSR`. This multiplies the result by $2^{N_{lfsr}} = 1/p$, the usual inverted-dropout scale, at no cost. The bias is not rescaled because the quantizer adds `bias << shift` first. The host must keep `shift ≥ N_LFSR` on such layers.
4. **One mask per filter tile (D8).** Stage 4 pops a new mask word on the first pooled pixel of every filter tile (a tile has `H_out·W_out` pixels, or a quarter of that when pooling). The IC replay pops one word per channel tile of the cached map. Both follow the same order as the golden model.
5. **Shortcut buffer (D7).** `wr_restart`/`wr_en` follow `start_compute` and the Stage 4 output of a `SC_WRITE` layer; `rd_restart`/`rd_next` follow `start_compute` and the PE output of a `SC_ADD` layer.
6. **Pooling.** `layer_start = start_compute`, `pool_width = W_OUT`.
7. **Mask-pop arbitration.** `sampler_mask_pop = (src_replay && state == S_INGRESS) ? replay_mask_pop : stage4_mask_pop`. The replay pops happen during the replay ingress, Stage 4's pops during compute.
8. **Stage 2** runs with `sampler_en = 1`. Its FIFO fills ahead of use and pauses when full (Fig. 10).
9. **Cycle counters.** From the cycle a layer is entered to its `layer_done`: `ingress` = cycles in `S_INGRESS` (ingress not hidden by prefetch), `compute` = `S_COMPUTE` + `S_DRAIN`, `stall` = `S_LAYER` + `S_ARM` (masks, weights, early-exit decision), `prefetch` = compute cycles during which the next layer was being loaded. They are latched with `layer_done` (`perf_valid`).

**Width constraint:** a replayed IC line (`PF×PV×DATA_WIDTH`) is fed into the ingress port (`PC×DATA_WIDTH`), so replay needs $P_F \cdot P_V = P_C$. A layer output beat is also the next layer's input beat, so the host flow needs the same.

**Host flow.** Write the descriptors, the weights and the per-filter parameters; set the weights-ready flag of each layer (all at once, or one by one while earlier layers run); load the seed; pulse `start_inference`; stream each layer's input when `dram_data_ready` is high; collect `layer_features_out`. Until an AXI master is added, **the host still moves layer outputs through DRAM**: the egress of layer L comes back as the input of the next DRAM-fed layer. Only the shortcut (SC buffer), the reused input (`REUSE`) and the cached layer N−B (IC) stay on chip.

### AXI wrapper (`rtl/axi/`)

- **`bcnn_axi_top.v`** is the top level for a Zynq block design. It puts an AXI4-Lite register block around `bcnn_top` for control, settings and results, one AXI4-Stream input for weights and layer inputs, one AXI4-Stream output for layer outputs (one packet per layer), a second output for U-Tagging's spilled lines, and an interrupt. The register map is in the file header and in `docs/02_axi_dsp_timing_round.md`.
- **`axis_packet_fifo.v`** turns the core's valid-only output into an AXI4-Stream. The newest beat waits in a holding register until either another beat or `layer_done` arrives, so `tlast` is always on the last beat of a layer. When fewer than 32 places are free it raises `almost_full`, which drives `egress_stall`.

## 4. UAMH Innovations (`rtl/UAMH/`)

The baseline caches layer N−B at full INT8 precision, treats every cached pixel the same, and always runs all S Monte Carlo samples. The three UAMH innovations make the IC buffer and the sample loop react to the data, building on the paper's IC (Section IV-B), its memory model (Section V-B: on-chip memory is the limiting resource) and Eq. 1:

| # | Innovation | Saves | Enable | Files |
|---|---|---|---|---|
| 1 | Uncertainty-Modulated Precision Storage (UMPS) | IC memory (up to 2×) | `umps_en` | `variance_analyzer.v`, `umps_packer.v`, `umps_unpacker.v`, `ic_buffer.v` |
| 2 | Closed-Loop Early-Exit Sample Throttling | Monte Carlo passes (latency, DRAM traffic, energy) | `early_exit_en` | `convergence_monitor.v`, `output_reducer.v`, `mc_sample_controller.v` |
| 3 | Uncertainty-Tagged Cache Lines (U-Tagging) | On-chip capacity for informative pixels on small-BRAM devices | `utag_en` | `uncertainty_tagger.v`, `u_tag_manager.v`, `ic_buffer.v`, `cache_reduction_engine.v` |

Common rules:
- **Default off.** Every enable defaults to 0 in the existing testbenches. When off, each innovation's logic is bypassed and timing is identical to the baseline.
- **Latched per inference.** Each enable is latched at `start_inference`, so a cached line is always decoded and replayed the way it was written.
- **Combinable.** UMPS and U-Tagging share the analyzer stage. Early exit is independent of both.

### 4.1 Innovation 1 — Uncertainty-Modulated Precision Storage (UMPS)

**Idea.** Many cached activations are small (after ReLU, most are near zero). A channel that fits the signed INT4 range [−8, +7] loses nothing when stored in 4 bits. When both channels of a pair (2k, 2k+1) fit, they share one byte, so the line shrinks from 64 bytes to as few as 32.

**Why a magnitude test, not a variance test.** Layer N−B is deterministic: its output is identical in every Monte Carlo sample, and it is cached during sample 1, before any sample-to-sample variance exists. The per-pixel channel magnitude is therefore used as the activity proxy. A channel is marked low only if it also fits INT4, so the truncation is **always lossless**; τ (`umps_thresh`) can only make the test stricter.

#### `rtl/UAMH/variance_analyzer.v`
- **Interface:** `valid_in`, `features_in`, `thresh_in` (τ) → `is_low_var` (1 bit per channel), `features_out` (registered copy), `valid_out`.
- **Logic:** `is_low_var[f] = (−8 ≤ val ≤ 7) && (−τ ≤ val ≤ τ)`, evaluated with one guard bit so −128 and −τ never overflow. **Latency:** 1 cycle.

#### `rtl/UAMH/umps_packer.v`
- **Interface:** `valid_in`, `umps_en`, `is_low_var`, `features_in` → `packed_features_out`, `pack_mask_out`, `packed_len_out`, `valid_out`.
- **Logic:** walks the pairs in order k = 0 … 31, appending each at a running byte position:
  - a packed pair emits one byte, `{ch[2k+1][3:0], ch[2k][3:0]}`;
  - any other pair emits `ch[2k]` and `ch[2k+1]` as two bytes.
- `pack_mask_out[2k] = pack_mask_out[2k+1] = 1` for packed pairs, and the line length is 32–64 bytes. With `umps_en = 0` the line passes through at 64 bytes with an all-zero mask. **Latency:** 1 cycle.

#### `rtl/UAMH/umps_unpacker.v`
- **Interface:** `valid_in`, `pack_mask_in`, `packed_features_in` → `unpacked_features_out`, `valid_out`.
- **Logic:** recomputes each pair's byte position from the mask exactly as the packer did. Each nibble is sign-extended (`{{4{n[3]}}, n}`); full bytes are copied. Decoding depends only on the metadata stored with each line, so the unpacker has no enable. **Latency:** 1 cycle.

#### Storage and integration
- **Variable-length storage:** a fixed 512-bit word would save nothing, so `ic_buffer.v` was rebuilt to store variable-length lines back to back (3.5.1). The IC memory size is unchanged; the number of lines it can hold rises up to 2×.
- **Precision metadata:** one bit per pair (32 bits per line) is kept alongside the data.
- **Path:** write `variance_analyzer` → `umps_packer` → `ic_buffer`; read `ic_buffer` → `umps_unpacker` → replay dropout. Both are bypassed when UMPS is off.
- **Telemetry:** `ic_lines_cached` and `ic_bytes_used`; the compression ratio is `ic_lines_cached × 64 / ic_bytes_used`.

### 4.2 Innovation 2 — Closed-Loop Early-Exit Sample Throttling

**Idea.** For an unambiguous input, the predictive distribution settles after a few passes, and running the remaining samples is wasted work. The hardware measures how much the running per-channel variance changes per pass. Once it stays within ε for K consecutive passes (after a warm-up of $S_{min}$), the loop stops and the results are finalized over the samples actually run.

$$\Delta\sigma^2_s = \max_f \left|\sigma^2_s[f] - \sigma^2_{s-1}[f]\right|, \qquad \text{exit when } \Delta\sigma^2 \le \varepsilon \text{ for } K \text{ consecutive passes with } s \ge S_{min}$$

#### `rtl/UAMH/convergence_monitor.v`
- **Interface:**
  - Inputs: `clear`, `sample_valid`, `sample_idx`, `current_variance`, `early_exit_en`, `early_exit_thresh` (ε), `min_samples` ($S_{min}$).
  - Outputs: `decision_valid` (1-cycle pulse), `early_exit_trigger` (pulses with `decision_valid`), `variance_delta_out` (saturated $\Delta\sigma^2$).
- **Logic:**
  - Keeps the previous pass's variance vector, computes the largest per-channel absolute change, and counts consecutive stable passes.
  - The first pass after `clear` has no predecessor and is never stable.
  - The trigger fires on the pass that brings the count to `CONV_STABILITY_COUNT` (K).
  - **Pipeline:** differences (1 cycle), $\log_2(P_F P_V)$ rounds of pairwise maximum (1 cycle each), then the comparison with ε and the count (1 cycle). For 16 channels the decision comes 6 cycles after `sample_valid`; `output_reducer.v` waits for it in `RED_DECIDE`.

#### Changes in Stage 5
- **`output_reducer.v`:** with early exit on, the exact running mean and variance are recomputed after **every** sample by dividing by s, so a stop at $s_{actual}$ needs no further correction. It then runs the monitor (`RED_EVAL` / `RED_DECIDE`) and reports `sample_decided` and `early_exit_trigger`.
- **`mc_sample_controller.v`:** when layer N of a sample s < S finishes, it raises `eval_pending` and holds the sample until the decision. "Converged" ends the inference at once (`inference_done`, `early_exit_triggered`); otherwise sample s+1 starts.
- **`bcnn_top.v`:** the layer controller waits in `S_LAYER` while `eval_pending` is high, so no weights or replay data are fetched for a sample that may be cancelled.

#### Why the controller waits
The reducer's divider takes about 35 cycles, but the next sample's layer would otherwise start a few cycles after `layer_done`. Waiting costs about 45 cycles per sample and only when early exit is enabled. That is small compared with a layer's compute time, and it is what makes the exit take effect immediately.

**Telemetry:** `samples_executed` ($s_{actual}$) and `early_exit_triggered`.

### 4.3 Innovation 3 — Uncertainty-Tagged Cache Lines (U-Tagging)

**Idea.** On a device whose IC buffer is smaller than the layer N−B map, the baseline silently drops whatever does not fit. U-Tagging grades each line by information content. Under memory pressure, flat background lines are spilled to DRAM so on-chip capacity stays available for informative lines. Every spilled line is brought back during replay, so results are unchanged.

#### `rtl/UAMH/uncertainty_tagger.v`
- **Interface:** `valid_in`, `features_in`, `is_low_var`, `zero_thresh`, `high_count_thresh` → `u_tag_out`, `valid_out`.
- **Logic:** `active` counts channels with \|val\| > `zero_thresh`; `high` counts channels that need INT8 precision.
  - `active == 0` → `UTAG_ZERO` (flat background).
  - otherwise `high ≥ high_count_thresh` → `UTAG_HIGH` (wide dynamic range).
  - otherwise → `UTAG_LOW` (confident, well bounded).
- `UTAG_PINNED` is reserved: it is never generated here and is never filtered. The tagger runs alongside the packer, so its tag is aligned with the packed line.

#### `rtl/UAMH/u_tag_manager.v`
- **Interface:**
  - Inputs: `clear`, `utag_en`, `line_valid_in`, `u_tag_in`, `ic_occupancy`, `ic_capacity`, `ic_full`.
  - Outputs: `admit_to_bram`, `spill_to_dram`, `high_u_cached_count`, `low_u_bypassed_count`.
- **Policy** (combinational; pressure = occupancy ≥ capacity × `UTAG_CAP_THRESH_PCT` / 100):

| Condition | Decision |
|---|---|
| `utag_en = 0` | admit while not full; never spill (baseline) |
| pressure and tag = `UTAG_ZERO` | spill |
| not full | admit |
| full | spill, `UTAG_HIGH` included (resident lines are never evicted) |

- **Units:** occupancy is measured in **bytes**, so UMPS compression is taken into account.
- **Telemetry:** the counters saturate and clear at inference start. `high_u_cached_count` counts admitted HIGH lines; `low_u_bypassed_count` counts spilled ZERO and LOW lines.

#### Spill round trip (in `cache_reduction_engine.v`)
A spilled line has to come back, otherwise replay would give layer N−B+1 fewer pixels than it needs. The DRAM egress of layer N−B cannot be reused, because it already carries sample 1's dropout mask.
1. **Spill:** a line that is not admitted leaves on `ic_spill_data` / `ic_spill_valid` as **unmasked INT8**, in order.
2. **Directory:** a 1-bit-per-line directory (`RAM_DEPTH` entries, since a replayed map must fit Stage 1's data buffer) records whether each line is resident or spilled.
3. **Replay:** a sequencer walks the lines in their original order.
   - Resident lines are read from the IC.
   - For a spilled line, `spill_req` raises `dram_data_ready`, and the host returns the next spilled line on `dram_data_in`.
   - A spilled line is only requested once all earlier IC reads have landed, so order is preserved. All-resident runs keep full speed.
   - Both kinds pass through the replay dropout, so every sample is re-masked as usual.

**Telemetry:** `high_u_cached_count`, `low_u_bypassed_count`, `current_line_u_tag` (tag of the last line replayed from the IC).

**When it matters:** with the default sizes (`IC_RAM_DEPTH` = `RAM_DEPTH` = 1024 rows), the IC can always hold the largest replayable map, so admission filtering never activates. U-Tagging targets builds where `IC_RAM_DEPTH` is set smaller to save BRAM.

---

## 5. Verification Suite & Results

All testbenches are self-checking and end with a pass/fail banner. Stimulus is driven on the **falling** clock edge. The clock is `always #2.27 clk = ~clk` (4.54 ns, about 220 MHz). `python scripts/run_tests.py` builds and runs all of them (see Section 6); every number below is from that run.

The system tests use **`scripts/dronet_golden.py`**, a bit-exact Python model of the hardware. It builds the network, picks random INT8 weights and per-filter scale/bias, chooses each layer's shift, reproduces the LFSR mask stream (with the warm-up) and the order in which masks are used, and writes the descriptor table, weight image, DRAM input stream, every expected egress beat, and the expected mean/variance after every sample. `test_benches/tb_dronet_top.v` plays the host: it loads everything, runs the inference, feeds the DRAM stream, returns spilled IC lines, and compares **every egress beat** and the final mean/variance.

| Test | Testbench | What it checks | Result |
|---|---|---|---|
| `stage1` | `tb_stage1_top.v` | Smart data buffer against 8 golden RAG cases (kernels 1–7, stride 1–4, padding on each side, row strips, several channel and filter tiles), with random pauses: address, pad, weight address, filter tile, `window_done` and the read data | **PASS**, 4222 reads exact |
| `adder` | `tb_adder_tree.v` | Generic adder tree for PC = 3, 8, 16, 20, 32, 64; 500 random vectors and corner values each | **PASS** |
| `params` | `tb_param_memories.v` | Weight memory (PC = PF = 16 and 64), quant parameter memory, descriptor table | **PASS** |
| `stage2` | `tb_bernoulli_sampler.v` | 128-cycle warm-up, every popped word against a reference LFSR/SIPO model (77 words), back-pressure, flush and new warm-up on seed load, keep rate | **PASS** |
| `stage3` | `tb_processing_engine.v` | Windows, ReLU, bypass, and per-filter scale/bias (Test 5) | **PASS** |
| `stage4` | `tb_functional_engine.v` | SC add and saturation, 2×2 max/avg pool, filter-wise dropout, and raster pooling of a 6×100 map with random data and random valid gaps (150 outputs per mode) | **PASS** |
| `monitor` | `tb_convergence_monitor.v` | Pipelined early-exit check against the original single-cycle algorithm, 2400 random passes each for 16, 5 and 1 channels, and `clear` during a check | **PASS** |
| `scbuf` | `tb_sc_buffer.v` | Write/read order with gaps, rewind, restart, overflow flag | **PASS** |
| `stage5` | `tb_cache_reduction_engine.v` | IC caching and replay, reduction, second inference | **PASS** |
| `convnet` | `tb_dronet_top.v` | 5-layer conv net, 20×20, S = 4: strided 5×5, 1×1/2, reused input, 4 filter tiles in the cached layer, FC | **PASS**, 404 beats + mean/var exact, 9.4 k cycles |
| `convnet_uamh` | same, `+umps +utag +early_exit` | UAMH paths on with a large IC | **PASS**, 100 lines in 1466 bytes |
| `mini` | same | **Mini-DroNet**, 40×40, all 11 layers, 3 residual blocks, PC = PF = 16, B = 1, S = 4 | **PASS**, 440 beats + mean/var exact, 30.0 k cycles |
| `mini_strips` | same, `+wstream +perf` | Layer 1 in 5 row strips, strips 2–5 prefetched; weights written during compute | **PASS**; strip ingress 1 cycle instead of 362; 19588 weight words written during compute |
| `uamh_spill` | same, 16-line IC, `+utag +expect_spill` | 32 cached lines in a 16-line IC: 16 spilled and returned in order every sample | **PASS** |
| `uamh_spill_umps` | same, `+umps +utag` | as above with UMPS | **PASS**, 16 lines in 248 bytes |
| `uamh_ee` | S = 16, `+early_exit +ee_eps=300 +expect_ee` | Early exit taken, results exact over the samples run | **PASS**, exit after 6 of 16 |
| `uamh_all` | S = 16, 16-line IC, all three | UMPS + U-Tagging + early exit together | **PASS**, 16 spilled, exit after 6 of 16 |
| `axi_convnet`, `axi_mini` | `tb_axi_top.v` | The same networks through the AXI ports of `bcnn_axi_top` only: random gaps, long pauses that fill the output buffer, two inferences in a row | **PASS** |
| `axi_spill` | same, 16-line IC, `+utag +umps` | Spilled lines out on the spill stream and back on the input stream | **PASS** |
| `axi_ee` | same, conv net, S = 16, `+early_exit` | Early exit seen through the registers | **PASS** |
| `full` (slow) | same, `+perf` | **Full DroNet 200×200**, layer 1 in 10 strips of 10 rows, S = 4 | **PASS**, 9640 beats + mean/var exact, 646 k cycles (2.9 ms at 220 MHz), about 9 minutes in Icarus |

The old system testbenches `tb_bcnn_top.v`, `tb_uamh_top.v` and `tb_benchmark.v` drove the removed per-layer ports and were deleted. Their checks are covered by the table above: the baseline flow by `convnet`/`mini`, the UAMH tests by `convnet_uamh` and the four `uamh_*` runs, and the benchmark by `scripts/run_hardware_benchmarks.py` (5.2). They remain in the git history of `base-UAMH`.

### 5.1 Full DroNet run in detail

- Layer 1 (5×5/2, pad 2, 32 filters = 2 tiles, max pool) runs as 10 strips of 10 conv rows. Each strip reads 21–22 input rows (with the halo) and has its own descriptor with its own top/bottom padding. Strips 2–10 are prefetched: their exposed ingress is 1 cycle, and 4600 cycles of loading are hidden behind each strip's compute.
- The three residual blocks: 50×50×32 → 25×25×32 → 13×13×64 → 7×7×128. The shortcut stays in the SC buffer (1250 beats for block 1), and the 3×3/2 convolution reuses the shortcut's input bank.
- Layer 20 (FC) is a 7×7 conv on the cached 7×7×128 map. Samples 2–4 skip layers 1–19 and replay the 392 cached lines with fresh masks (8 channel tiles, so 8 mask words per sample).
- Cycle split: compute 631 k, exposed ingress 15 k, stall 46.

### 5.2 Hardware benchmark (`scripts/run_hardware_benchmarks.py`)

Case 3 is the paper baseline (UAMH off, IC sized for the cached map). Case 4 turns on UMPS, U-Tagging and early exit with half the IC. Both run the mini-DroNet with S = 16 and must pass bit-exact. Results are written to `data/hardware_benchmark_dronet.json`.

| | Case 3 | Case 4 |
|---|---|---|
| Cycles | 31020 (141.0 µs) | 30457 (138.4 µs) |
| Samples run | 16 | 6 (early exit) |
| IC size | 512 bytes | 256 bytes |
| Lines spilled | 0 | 16 |
| Off-chip beats (in + egress + spill) | 2488 | 2574 |

With B = 1, the Monte Carlo part of DroNet is only the FC layer, so early exit saves little time (1.8 %). The main gain on this network is the halved IC. The older ResNet-tile results in `data/hardware_benchmark.json` and `data/benchmark_report.md` were made with the old design and are kept unchanged.

### 5.3 Bugs found and fixed through verification

| Module | Bug | Fix |
|---|---|---|
| `pooling_unit_2d.v` | `[i*DW-1 +: DW]` slicing → X on channel 0 and misalignment elsewhere | `[i*DW +: DW]` plus explicit `$signed` |
| `dropout_engine.v` | New mask per pixel, popped one cycle late | Filter-wise `mask_load` latch, combinational FWFT pop |
| `read_addr_gen.v` | `window_done` always high; `re_b` misaligned with the address; last address never read | Read-aligned strobes; `window_done` only at window end; new `last_window` |
| `smart_data_buffer.v` | Valid and `window_done` one cycle ahead of BRAM data | One-cycle delayed strobes |
| `data_ingress_engine.v` | `ingress_done` never cleared | Cleared in IDLE |
| `processing_unit.v` | `feature_valid` one cycle ahead of the ReLU output | `relu_valid` register |
| `functional_engine.v` | No pre-dropout tap for IC | `premask_features_out` / `premask_valid_out` |
| `bernoulli_sampler.v` | The first 128 mask bits were the seed | 128-cycle warm-up and `sampler_ready` (D14) |
| `bcnn_top.v` | A dropped-out input was not rescaled | Shift − N_LFSR on masked-input layers (D13) |
| Golden model | Strip halo 2 rows too tall; each strip had its own shift | Last input row 2o+2; one shift per conv |

## 6. Build, Simulation & Toolchain Guide

### 6.1 Prerequisites (Windows)

1. **Icarus Verilog** 11 or later (`iverilog`, `vvp` on `PATH`). The Windows installer from bleyer.org/icarus adds both. Version 12/13 devel builds also work.
2. **Python 3** with **numpy** (for the golden model and the regression runner).
3. **GTKWave** (bundled with the Icarus Windows installer) or **Surfer** to view waveforms.
4. Run every command from the **repository root** (`BCNN-UAMH\`). `-I rtl` resolves `` `include "bcnn_pkg.vh" `` and `-g2005-sv` selects the language level used throughout. All outputs go to `sim\` (ignored by git); the runner creates the folders it needs.

### 6.2 Run everything (Windows `cmd`)

```bat
python scripts\run_tests.py
```

This builds and runs every test of Section 5 except the slow 200×200 run (about 3 minutes in total) and prints one PASS/FAIL line per test. Logs are in `sim\regress\<name>.log`. Other forms:

```bat
python scripts\run_tests.py --list
python scripts\run_tests.py mini uamh_all
python scripts\run_tests.py full
python scripts\run_tests.py --all
python scripts\run_hardware_benchmarks.py
```

`full` is the 200×200 DroNet (about 9 minutes). `--all` runs everything including `full`. `run_hardware_benchmarks.py` adds `--full` for the 200×200 workload.

### 6.3 Run one system test by hand (Windows `cmd`)

`rtl\rtl_files.f` lists every RTL source of `bcnn_axi_top` and `bcnn_top`, so no wildcards are needed:

```bat
python scripts\dronet_golden.py --preset mini --out sim/dronet_mini
iverilog -I rtl -I sim/dronet_mini -g2005-sv -o sim/dronet_mini/tb.out -c rtl/rtl_files.f test_benches/tb_dronet_top.v
vvp -n sim/dronet_mini/tb.out +nodump
```

Golden model options: `--preset mini|full|convnet`, `--H/--W` (custom size), `--strip-rows N` (layer 1 in strips of N conv rows, N even), `--S`, `--B`, `--seed`, `--rng`, `--ic-depth N` (force a small IC), `--pc/--pf`. The folder gets `tb_cfg.vh`, the hex files and `layers.txt` (one line per hardware layer plus the expected results).

Testbench plusargs: `+nodump`, `+umps`, `+utag`, `+early_exit`, `+ee_eps=<n>` (default 60), `+wstream` (weights written during the run), `+perf` (per-layer cycle counters), `+expect_ee`, `+expect_spill`.

### 6.4 Unit tests by hand (Windows `cmd`)

```bat
python scripts\dronet_golden.py --rag-test --out sim/rag_test
iverilog -I rtl -I sim/rag_test -g2005-sv -o sim/stage1.out rtl/stage1_buffers/ram_bank.v rtl/stage1_buffers/tree_fanout.v rtl/stage1_buffers/crossbar_switch.v rtl/stage1_buffers/data_ingress_engine.v rtl/stage1_buffers/read_addr_gen.v rtl/stage1_buffers/weight_memory.v rtl/stage1_buffers/smart_data_buffer.v test_benches/tb_stage1_top.v
vvp -n sim/stage1.out
```

```bat
iverilog -I rtl -g2005-sv -o sim/stage2.out rtl/stage2_sampler/lfsr_128bit.v rtl/stage2_sampler/sipo_shift_reg.v rtl/stage2_sampler/mask_fifo.v rtl/stage2_sampler/bernoulli_sampler.v test_benches/tb_bernoulli_sampler.v
vvp -n sim/stage2.out
```

```bat
iverilog -I rtl -g2005-sv -o sim/stage3.out rtl/stage3_pe_array/multiplier_array.v rtl/stage3_pe_array/adder_tree.v rtl/stage3_pe_array/mac_unit.v rtl/stage3_pe_array/accumulator_32bit.v rtl/stage3_pe_array/linear_quantizer.v rtl/stage3_pe_array/relu_unit.v rtl/stage3_pe_array/processing_unit.v rtl/stage3_pe_array/processing_engine.v rtl/stage3_pe_array/quant_param_memory.v test_benches/tb_processing_engine.v
vvp -n sim/stage3.out
```

```bat
iverilog -I rtl -g2005-sv -o sim/stage4.out rtl/stage2_sampler/lfsr_128bit.v rtl/stage2_sampler/sipo_shift_reg.v rtl/stage2_sampler/mask_fifo.v rtl/stage2_sampler/bernoulli_sampler.v rtl/stage4_functional/sc_addition_unit.v rtl/stage4_functional/pooling_unit_2d.v rtl/stage4_functional/dropout_engine.v rtl/stage4_functional/sc_buffer.v rtl/stage4_functional/functional_engine.v test_benches/tb_functional_engine.v
vvp -n sim/stage4.out
```

```bat
iverilog -I rtl -g2005-sv -o sim/stage5.out rtl/stage4_functional/dropout_engine.v rtl/UAMH/variance_analyzer.v rtl/UAMH/umps_packer.v rtl/UAMH/umps_unpacker.v rtl/UAMH/uncertainty_tagger.v rtl/UAMH/u_tag_manager.v rtl/UAMH/convergence_monitor.v rtl/stage5_cache_reduction/ic_buffer.v rtl/stage5_cache_reduction/mc_sample_controller.v rtl/stage5_cache_reduction/output_reducer.v rtl/stage5_cache_reduction/cache_reduction_engine.v test_benches/tb_cache_reduction_engine.v
vvp -n sim/stage5.out
```

The other unit tests (`tb_adder_tree.v`, `tb_param_memories.v`, `tb_sc_buffer.v`) build the same way from the module they test; the exact file lists are in `scripts/run_tests.py`.

Each run ends with a banner such as `ALL DRONET SYSTEM TEST CASES PASSED PERFECTLY! (0 ERRORS)`. On failure it ends with `TESTBENCH COMPLETED WITH n ERRORS.` and prints `[ERROR]` lines (for the system test: the beat, sample, layer, filter, value and expected value).

### 6.5 Waveforms

| Testbench | VCD file |
|---|---|
| Stage 2 / 3 / 4 / 5 | `sim/stage2/stage2_simulation.vcd` … `sim/stage5/stage5_simulation.vcd` |
| System (`tb_dronet_top.v`, without `+nodump`) | `sim/dronet_top_simulation.vcd` (top-level signals only) |

```bat
gtkwave sim/stage5/stage5_simulation.vcd
surfer sim/dronet_top_simulation.vcd
```

Useful signals in the system: `dut.state`, `dut.cur` (descriptor of the running layer), `dut.src_replay`, `dut.ping_pong_sel`, `dut.pf_issued`, `dut.s1_read_issue`, `dut.s1_w_addr`, `dut.s1_f_tile`, `dut.pe_features_valid`, `dut.premask_valid`, `dut.stage4_mask_load`, `dut.sampler_mask_count`, `dut.u_stage5.u_mc_ctrl.sample_idx`, `dut.u_stage5.u_mc_ctrl.layer_idx`, `reduction_done`.

### 6.6 Vivado synthesis check

```bat
E:\Xilinx\Vivado\2024.1\bin\vivado.bat -mode batch -source scripts/vivado/synth_check.tcl
```

Synthesizes `bcnn_axi_top` for the PYNQ-ZU chip with a 100 MHz clock, without touching any Vivado project. The reports are written to `sim/vivado_synth/<module>/`. It takes about 5 minutes; `-tclargs processing_engine clk` checks a single module. Use your own Vivado path.

### 6.7 Writing new tests

- Drive inputs on `@(negedge clk)` and sample DUT outputs at the falling edge, or inside `always @(posedge clk)` monitors.
- The Stage 2 FIFO is FWFT: read `mask_out` first, then pop for exactly one cycle, and only when `mask_valid` is high.
- For a new network, add a builder to `scripts/dronet_golden.py` (a list of hardware layer dicts) and reuse `tb_dronet_top.v` unchanged.
- Set a layer's weights-ready flag only after all its weights are written, and do not overwrite the weights of a layer that may still run (the MC samples rerun layers N−B+1..N).
- With U-Tagging on, the host must store `ic_spill_data` beats in order and, during replay layers, answer each `dram_data_ready` with the next stored line.

## 7. Known Limitations & Deviations from the Paper

| Area | Current behaviour | Paper / general requirement |
|---|---|---|
| Off-chip data movement | **The host still moves layer outputs through DRAM** until an AXI master is added: the egress of a layer comes back as the input of the next DRAM-fed layer. Only the shortcut, a reused input and the cached layer N−B stay on chip | The paper's NNE reads and writes DRAM itself |
| Prefetch | Only for layers whose input does not depend on the previous layer (layer-1 row strips). Other layers wait for their full ingress | — |
| Vector parallelism | Only PV = 1. Ingress writes the same beat to all PV groups; the crossbar is an identity route | Fig. 6/7 distribute pixels across PV bank groups |
| 3D convolution | Removed with the new RAG (no KL / frame loop) | Section III-B (3D CNNs) |
| Kernel and stride | Kernels 1..7 and strides 1..4 are verified (fields allow up to 15 and 7) | — |
| Data bank size | A layer's whole input must fit `RAM_DEPTH` beats (one bank set); larger first layers must use row strips | — |
| Pooling | 2×2 stride 2 only, on an even conv output; rows up to `MAX_POOL_W` | Other pool sizes |
| Shortcut | One SC buffer (one block at a time); the adding layer must produce its outputs in the same order and number as the shortcut layer | Fig. 9 |
| Masks | The FIFO must hold the masks of a layer before it starts (capped at 64 words); the sampler refills one word in PF cycles | — |
| D13 rescale | Applied as `shift − N_LFSR`; the host must keep `shift ≥ N_LFSR` on layers after N−B | Inverted dropout |
| Width coupling | Replay and the host flow need PF × PV = PC | — |
| IC without U-Tagging | The IC must hold the whole cached map; if it does not and U-Tagging is off, replay waits forever | — |
| Adder tree / DSP | Combinational tree, one DSP per multiplier | Two INT8 multipliers per DSP (Section V-B) |
| Layer drain | Fixed `PIPE_DRAIN` of 12 cycles | Must be updated if a pipeline stage is added |
| Reducer | One output vector per sample (the final layer must give exactly one beat); integer mean and variance; no sigmoid/softmax | The paper reports aPE / ECE on probabilities |
| Clock | 220 MHz in the testbenches; Vivado synthesis meets 100 MHz on the PYNQ-ZU chip (estimate before place and route, `docs/02_axi_dsp_timing_round.md`) | 225 MHz on Arria 10 SX660 (Section VI-A) |
| UMPS | Requires `DATA_WIDTH = 2 × INT4_WIDTH` and an even, power-of-two PF × PV; lossless INT4 only | — |
| U-Tagging | Resident lines are never evicted; the host must accept every spill beat and return spilled lines in order | — |
| Early-exit overhead | About 45 cycles per sample spent waiting for the decision, only when enabled | — |
| Old benchmark suite | `scripts/export_resnet_hex.py`, `evaluate_cpu_bcnn.py` and `generate_benchmark_summary.py` still describe the old ResNet-tile workload; `tb_benchmark.v` was removed | — |
