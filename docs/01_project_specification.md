# 01. Project specification

State of the project at commit `e56ed39` on branch `dronet-rtl`, before the AXI round. Later changes are in the next numbered documents.

## 1. What the project is

A Bayesian neural network accelerator in Verilog for the PYNQ-ZU board, meant for a small camera car. For each camera frame it gives a steering value, a collision value, and how uncertain the network is about each of them.

The uncertainty comes from Monte Carlo Dropout. The last part of the network runs several times on the same frame, each time with a different random set of channels switched off. The mean of the runs is the prediction, and their variance is the uncertainty.

| Item | Choice |
|---|---|
| Base paper | Fan et al., "FPGA-based Acceleration for Bayesian Convolutional Neural Networks", IEEE TCAD (`BCNN.pdf`) |
| Network | PULP-DroNet style, 200×200 grey image, 2 outputs |
| Number format | INT8 inputs, weights and outputs, 32-bit accumulators |
| Board and chip | PYNQ-ZU, `xczu5eg-sfvc784-1-e` |
| Parallelism | PC = PF = 16: 16 input channels × 16 filters, 256 multiplications per clock cycle |
| Clock target | 100 MHz on the board. The testbenches use a 220 MHz clock, which only affects simulated time. |
| Tools | Icarus Verilog and Python for tests, Vivado 2024.1 for the FPGA |

## 2. What we added to the paper

These three features are ours (UAMH). Each can be switched off, and then the design behaves like the paper's baseline.

| Feature | What it does |
|---|---|
| UMPS | Stores pairs of small values in 4 bits each inside the cache. No information is lost. |
| Early exit | Stops the Monte Carlo runs once the variance no longer changes. |
| U-Tagging | Marks each cache line by how much information it holds, and moves flat lines to external memory when the cache is nearly full. |

## 3. How one frame is processed

1. The host writes the layer descriptors, the weights and the scale and bias of every filter. This is done once.
2. The host starts an inference and sends the image.
3. The controller runs one layer at a time. It loads the layer's input, computes, waits for the pipeline to empty, and moves on.
4. The output of the layer before the Bayesian layer is kept in the intermediate cache (IC).
5. For Monte Carlo samples 2 to S, only the Bayesian layer runs again. It reads the cached map with a new random mask, so the first 19 hardware layers are not repeated.
6. The output reducer gives the mean and the variance of the S results.

## 4. The hardware

| Stage | Folder | Job |
|---|---|---|
| 1 | `rtl/stage1_buffers` | Two input buffers (one fills while the other is read), the read address generator, the weight memory |
| 2 | `rtl/stage2_sampler` | 128-bit LFSR that makes the random dropout masks in the background |
| 3 | `rtl/stage3_pe_array` | 16 processing units. Each has 16 multipliers, an adder tree, an accumulator, a requantizer and a ReLU. |
| 4 | `rtl/stage4_functional` | Shortcut addition, 2×2 pooling, dropout |
| 5 | `rtl/stage5_cache_reduction` | Intermediate cache, Monte Carlo loop control, mean and variance |
| UAMH | `rtl/UAMH` | The three added features |
| Top | `rtl/bcnn_top.v`, `rtl/layer_desc_table.v` | Controller and layer table |

Clock cycles from a buffer read to the stage 4 output: buffer 1, multiply and add 1, accumulate 1, requantize 1, ReLU 1, pool 1, dropout 1. That is 7 in total.

### Memory sizes needed by the 200×200 DroNet

| Memory | Size | Default in `bcnn_pkg.vh` at this commit |
|---|---|---|
| Input buffer (`RAM_DEPTH`) | 8192 words | 1024 |
| Weight memory (`WEIGHT_DEPTH`) | 2048 rows, 1638 used | 2048 |
| Scale and bias (`BIAS_DEPTH`) | 1024 entries, 720 used | 1024 |
| Intermediate cache (`IC_RAM_DEPTH`) | 512 lines, 392 used | 1024 |
| Shortcut buffer (`SC_DEPTH`) | 1250 beats, all used by block 1 | 1280, set in `bcnn_top.v` |
| Widest pooled row (`MAX_POOL_W`) | 100 | 256, set in `bcnn_top.v` |

PC and PF defaults were 64 at this commit. The DroNet tests set them to 16.

## 5. DroNet on the hardware

The first convolution does not fit in the input buffer at once, so it runs as 10 strips of 10 output rows. The network therefore takes 20 hardware layers.

| Hardware layer | Operation | Input | Output |
|---|---|---|---|
| 1 to 10 | 5×5 convolution, stride 2, then 2×2 max pooling | 200×200×1 | 50×50×32 |
| 11 | Block 1 shortcut: 1×1, stride 2 | 50×50×32 | 25×25×32, kept in the shortcut buffer |
| 12 | Block 1: 3×3, stride 2 | same input as 11 | 25×25×32 |
| 13 | Block 1: 3×3, then add the shortcut | 25×25×32 | 25×25×32 |
| 14 to 16 | Block 2, same pattern | 25×25×32 | 13×13×64 |
| 17 to 19 | Block 3, same pattern | 13×13×64 | 7×7×128, kept in the cache |
| 20 | Fully connected layer, written as a 7×7 convolution. This is the Bayesian layer. | 7×7×128 | 2 values |

Apart from the shortcuts, the reused inputs and the cached map, each layer's output goes to external memory and comes back as the next layer's input. The host has to move it.

## 6. Interface of `bcnn_top`

The ports are plain signals, about 1,550 pins in total, which is far more than the chip has. The design can only be used inside a larger one.

- **Loading:** descriptor table, weight memory, scale and bias, one "weights ready" flag per layer
- **Data in:** 128-bit words with valid and ready
- **Data out:** 128-bit words with valid only. The receiver cannot make the accelerator wait.
- **Control and results:** start, busy, settings, mean, variance, cycle counters

The descriptor fields are listed in `documentation.md`, section "Master Top-Level".

## 7. Test results at this commit

`scripts/dronet_golden.py` is a Python model that gives the exact expected value of every output.

| Test | Result |
|---|---|
| 16 tests in the default set | All pass in Icarus Verilog |
| Full 200×200 DroNet, S = 4 | All 9,640 output words, mean and variance exact. 646,000 cycles, which is 6.5 ms at 100 MHz without the time the host needs to move data. |

The weights in these tests are random numbers. They show that the hardware computes correctly, not how well the network drives.

### Vivado synthesis

Vivado 2024.1, DroNet sizes, out of context, 100 MHz:

| Resource | Used | Share of the chip |
|---|---|---|
| LUT | 37.6k | 32% |
| Block RAM tiles | 72.5 | 50% |
| UltraRAM | 34 | 53% |
| DSP | 38 | 3% |

| Problem | Detail |
|---|---|
| Timing | Setup misses 100 MHz by 1.701 ns on 5 endpoints. The path is the early-exit check, which compares 16 variances one after another in a single clock cycle. |
| Multipliers | All 256 are built from LUTs instead of DSPs. |
| Pins | The top level cannot be placed on the chip by itself. |

## 8. Known limits

- The host moves layer outputs through external memory.
- Only one pixel per cycle per channel group (PV = 1). The paper also describes PV > 1.
- 2×2 pooling only, one shortcut at a time, and no 3D convolution.
- Without U-Tagging, the cached map must fit in the intermediate cache.
- One multiplication per multiplier. The paper packs two into one DSP.
- Nothing has run on the board yet.

Document 02 deals with the timing, the multipliers and the pins.
