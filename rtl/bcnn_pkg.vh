//==============================================================================
// Package: bcnn_pkg.vh
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Target Architecture: Intel Arria 10 / Xilinx UltraScale FPGA
//------------------------------------------------------------------------------
// Purpose:
//   Master header file containing global macros, parallelism parameters, 
//   memory depths, and parameterizable bit-width specifications.
//
// Architectural Scope:
//   - Configures Channel (PC), Vector (PV), and Filter (PF) parallelism.
//   - Defines dimension widths to ensure zero hardcoded bit-widths in RTL.
//==============================================================================

`ifndef BCN_PKG_VH
`define BCN_PKG_VH

// Stage 1
`define DATA_WIDTH 8
`define RAM_DEPTH 8192
`define ADDR_WIDTH 13 // $clog2(RAM_DEPTH=8192)

`define PC 16
`define PV 1
`define PF 16

`define DIM_WIDTH 16  // Width for H, W
`define TILE_CNT_WIDTH  10   // Width for C_tiles, W_tiles, F_tiles - actually derived C/Pc and W/Pw
`define KERNEL_DIM_WIDTH  4  // Width for KH, KW, KL
`define STRIDE_WIDTH  3      // Width for Stride

`define FIFO_DEPTH 512   // legacy (old weight FIFO), unused since the weight memory

// Weight memory (Step 2): PF banks, each PC bytes wide, WEIGHT_DEPTH words deep
`define WEIGHT_DEPTH 2048
`define WEIGHT_ADDR_WIDTH 11 // $clog2(WEIGHT_DEPTH)
// Per-filter scale / bias memory: BIAS_DEPTH entries in PF banks
`define BIAS_DEPTH 1024
`define BIAS_ADDR_WIDTH 10   // $clog2(BIAS_DEPTH)
`define PAD_WIDTH 3          // per-side zero padding 0..7

// -------------------------------------------------------------
// Layer descriptor (one entry per layer, written by the host)
// Field LSB positions and widths; widths are fixed so the host
// format does not change with the RTL parameters.
// -------------------------------------------------------------
`define DESC_WIDTH      160
`define DESC_DIM_W      16
`define DESC_TILE_W     10
`define DESC_K_W        4
`define DESC_STRIDE_W   3
`define DESC_PAD_W      3
`define DESC_ADDR_W     16
`define DESC_SHIFT_W    5
`define DESC_H_IN       0    // input rows (of this strip)
`define DESC_W_IN       16   // input columns
`define DESC_H_OUT      32   // convolution output rows (before pooling)
`define DESC_W_OUT      48   // convolution output columns (before pooling)
`define DESC_C_TILES    64   // input channel tiles  (C / PC)
`define DESC_F_TILES    74   // output filter tiles  (F / PF)
`define DESC_KH         84
`define DESC_KW         88
`define DESC_STRIDE     92
`define DESC_PAD_T      95
`define DESC_PAD_B      98   // informative: bottom / right padding follow from H_out, W_out
`define DESC_PAD_L      101
`define DESC_PAD_R      104
`define DESC_W_BASE     107  // first weight-memory word of this layer
`define DESC_B_BASE     123  // first scale/bias entry (multiple of PF)
`define DESC_SHIFT      139  // requantizer shift
`define DESC_RELU_IN    144  // zero negative inputs on the read path
`define DESC_RELU_OUT   145  // ReLU after the requantizer
`define DESC_POOL       146  // 2 bits, POOL_MODE_*
`define DESC_SC_WRITE   148  // write the layer output into the SC buffer
`define DESC_SC_ADD     149  // add the SC buffer to the layer output
`define DESC_REUSE      150  // reuse the previous layer's input bank (no ingress)
`define DESC_EGRESS     151  // drive layer_features_out
`define DESC_PREFETCH   152  // input does not depend on the previous layer (may ingress early)

// Stage 2
`define LFSR_WIDTH 128
`define LFSR_TAP1 127 // 4-Tap Polynomial: x^128 + x^126 + x^125 + x^120 + 1 - in paper
`define LFSR_TAP2 125 
`define LFSR_TAP3 100 // Polynomial used here: // Primitive Polynomial: x^128 + x^126 + x^101 + x^99 + 1
`define LFSR_TAP4 98
`define N_LFSR 1  // 50 PERCENT PROB
`define SIPO_CNT_WIDTH 4  // $clog2(PF): count till 16
`define MASK_FIFO_DEPTH 64 
`define MASK_FIFO_ADDR 6  // 2^6 addresses in MASK_FIFO

//stage 3
`define LOG2_PC 4  // $clog2(PC) -> log2(16) = 4 levels (default only; Stage 3 modules derive it from PC)
`define MULT_OUT_WIDTH 16
`define ADDR_TREE_WIDTH 20  // 16 bit + log2(16) (default only; Stage 3 modules derive MULT_OUT_WIDTH + $clog2(PC))
`define ACCUM_WIDTH 32
`define QUANT_SCALE_WIDTH 16   // 16-bit fixed-point quantization scale multiplier
`define QUANT_SHIFT_WIDTH 5
`define QUANT_BIAS_WIDTH 32  

//Stage 4
`define POOL_MODE_WIDTH 2    // 2-bit mode: 00=Bypass, 01=Max Pool, 10=Avg Pool
`define POOL_MODE_BYPASS 2'b00
`define POOL_MODE_MAX 2'b01
`define POOL_MODE_AVG 2'b10
`define POOL_WIN_SIZE 4    // 2x2 spatial pooling window (4 pixels)
`define POOL_CNT_WIDTH 2   // $clog2(POOL_WIN_SIZE) = 2 bits (0 to 3)
`define MAX_POOL_W 100     // widest conv output row that is pooled (DroNet conv1: 100)
`define SC_DEPTH 1250      // shortcut buffer beats of PF bytes (DroNet block 1: 25*25*32 bytes)

// Stage 5: Cache Reduction & Uncertainty Parameters

`define MAX_SAMPLES 100         // Maximum Monte Carlo samples S
`define SAMPLE_CNT_WIDTH 7           // $clog2(MAX_SAMPLES) (0 to 100)
`define LAYER_CNT_WIDTH 6           // Supports up to 64 layers N
`define IC_RAM_DEPTH 512         // Depth of Intermediate-Layer Cache BRAM
`define IC_ADDR_WIDTH 9          // $clog2(IC_RAM_DEPTH)
`define REDUCER_ACCUM_WIDTH 24          // Accumulator width for S samples: DATA_WIDTH + SAMPLE_CNT_WIDTH + margin
`define VAR_ACCUM_WIDTH 32          // Variance sum-of-squares accumulator width

// -------------------------------------------------------------
// UAMH Innovation 1: UMPS Parameters
// -------------------------------------------------------------
`define INT4_WIDTH 4 // Truncated precision width
`define UMPS_THRESH_WIDTH 8 // Threshold bit-width
`define UMPS_DEFAULT_THRESH 8'sd16 // Default variance/activity threshold (INT8)
`define PRECISION_MODE_INT8 1'b0 // Full precision mode
`define PRECISION_MODE_INT4 1'b1 // Packed 4-bit precision mode

// -------------------------------------------------------------
// UAMH Innovation 3: U-Tagging Parameters
// -------------------------------------------------------------
`define UTAG_WIDTH 2 // 2-bit Uncertainty Tag
`define UTAG_ZERO 2'b00 // Inactive / Zero-activity line
`define UTAG_LOW 2'b01 // Confident / Low-uncertainty line
`define UTAG_HIGH 2'b10 // Ambiguous / High-uncertainty line
`define UTAG_PINNED 2'b11 // Safety-critical / Pinned line
`define UTAG_ZERO_THRESH 8'sd4 // Absolute magnitude below which a channel is considered zero
`define UTAG_HIGH_COUNT_TH 6'd8 // Number of active/high channels required to classify line as UTAG_HIGH
`define UTAG_CAP_THRESH_PCT 80 // Percentage of IC buffer occupancy to trigger admission filtering (80%)

// -------------------------------------------------------------
// UAMH Innovation 2: Early-Exit Convergence Parameters
// -------------------------------------------------------------
`define EARLY_EXIT_THRESH_WIDTH 16 // Variance delta threshold bit-width
`define DEFAULT_EXIT_THRESH 16'd4 // Default convergence variance tolerance epsilon
`define MIN_SAMPLES_EXIT 4 // Minimum mandatory samples before early exit (S_min >= 2 for variance)
`define CONV_STABILITY_COUNT 2 // Number of consecutive stable passes required to exit (K)

`endif