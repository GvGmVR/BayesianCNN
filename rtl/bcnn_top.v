//==============================================================================
// Module: bcnn_top.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: Top - Master System Integration (NNE + Bernoulli Sampler + IC)
//------------------------------------------------------------------------------
// Purpose:
//   Master chip wrapper integrating all five stages into the accelerator of
//   Fig. 4 in Fan et al.: smart buffers, Bernoulli sampler, processing engine,
//   functional/dropout engine, and intermediate-layer caching with output
//   reduction, plus the layer-level Controller that sequences them from a
//   host-written layer descriptor table.
//
// Architectural Inputs:
//   - clk, rst_n            : Clock (220 MHz) and active-low reset.
//   - start_inference       : 1-cycle strobe to run an S-sample inference.
//   - total_layers_N, bayesian_layers_B, total_samples_S : Network config.
//   - desc_wr_en/addr/data  : layer descriptor table write port (one
//                             descriptor per layer, field map in bcnn_pkg.vh).
//   - weight_wr_en/bank/addr/data : weight memory write port, PC bytes of
//                             one filter per beat; weights stay resident for
//                             all MC samples.
//   - qparam_wr_en/addr/scale/bias : per-filter requantization parameters.
//   - wready_set, wready_layer, wready_clear : per-layer "weights ready"
//                             flags. A layer does not start computing until
//                             the host has set its flag, so the host may
//                             write the weights of later layers while earlier
//                             layers compute (the write port is independent).
//   - dram_data_valid, dram_data_in : layer input stream (PC bytes per beat,
//                             (c_tile, h, w) order).
//   - egress_stall          : 1 = issue no new reads. Beats already in the
//                             pipeline still come out (fewer than 16), so the
//                             receiver must raise it that early. Tie to 0 if
//                             the receiver can take one beat every cycle.
//   - load_seed, seed_in    : Stage 2 LFSR re-seeding (starts the warm-up).
//   - umps_en, umps_thresh, utag_en, utag_zero_thresh, utag_high_count_th,
//     early_exit_en, early_exit_thresh, early_exit_min_samples : UAMH
//                             innovations, tie the enables to 0 for baseline.
//
// Architectural Outputs:
//   - busy, inference_done  : Inference status.
//   - dram_data_ready       : Ingress ready. During an IC replay layer it instead
//                             requests the next spilled line (U-Tagging).
//   - sampler_ready         : Stage 2 warm-up finished.
//   - mean_prediction, uncertainty_score, reduction_done : Eq. 1 results.
//   - layer_features_out, layer_features_valid : Layer output egress
//                             ((f_tile, h, w) order, only if egress_en).
//   - layer_done            : 1-cycle strobe once a layer has fully drained.
//   - sc_overflow           : Sticky: a shortcut map was larger than SC_DEPTH.
//   - perf_valid, perf_layer, perf_ingress_cycles, perf_compute_cycles,
//     perf_stall_cycles, perf_prefetch_cycles : per-layer cycle counters,
//                             updated with layer_done (see the controller).
//   - current_layer, current_sample : layer / MC sample being executed.
//   - ic_*, high_u_cached_count, low_u_bypassed_count, current_line_u_tag,
//     early_exit_triggered, samples_executed, eval_pending : UAMH telemetry
//                             (unchanged from the baseline design).
//
// Description:
//   Every layer runs as: ingress -> compute -> drain -> advance (Sec. III-A).
//   The controller reads descriptor[layer_idx] when a layer starts. The input
//   of a layer comes from DRAM, from the same bank again (reuse_input), or,
//   for layer N-B+1 of samples 2..S, from the on-chip IC buffer with a fresh
//   MCD mask (Sec. IV-B, Fig. 11(c)); layers 1..N-B are skipped for those
//   samples. A layer whose descriptor has the prefetch flag (row strips of
//   layer 1) is loaded into the free bank while the previous layer computes,
//   so its ingress is hidden. The RAG walks filter tiles outermost, so one input bank serves
//   all F/PF tiles. The weight address and the filter tile travel with each
//   read: the weight memory answers in the data BRAM's cycle, and the per-
//   filter scale/bias row is read three cycles later so it reaches the
//   requantizer together with the accumulator result.
//   Constraints: PF x PV == PC (a layer output beat is the next layer's input
//   beat), PV = 1, RAM_DEPTH a power of two.
//==============================================================================

`include "bcnn_pkg.vh"

module bcnn_top #(
    parameter DATA_WIDTH = `DATA_WIDTH,
    parameter PC = `PC,
    parameter PF = `PF,
    parameter PV = `PV,
    parameter RAM_DEPTH = `RAM_DEPTH,
    parameter ADDR_WIDTH = $clog2(RAM_DEPTH),
    parameter DIM_WIDTH = `DIM_WIDTH,
    parameter TILE_CNT_WIDTH = `TILE_CNT_WIDTH,
    parameter KERNEL_DIM_WIDTH = `KERNEL_DIM_WIDTH,
    parameter STRIDE_WIDTH = `STRIDE_WIDTH,
    parameter PAD_WIDTH = `PAD_WIDTH,
    parameter LAYER_CNT_WIDTH = `LAYER_CNT_WIDTH,
    parameter SAMPLE_CNT_WIDTH = `SAMPLE_CNT_WIDTH,
    parameter QUANT_SCALE_WIDTH = `QUANT_SCALE_WIDTH,
    parameter QUANT_SHIFT_WIDTH = `QUANT_SHIFT_WIDTH,
    parameter QUANT_BIAS_WIDTH = `QUANT_BIAS_WIDTH,
    parameter POOL_MODE_WIDTH = `POOL_MODE_WIDTH,
    parameter MAX_POOL_W = `MAX_POOL_W,                // widest conv output row that is pooled
    parameter SC_DEPTH = `SC_DEPTH,                 // shortcut buffer beats (PF x PV bytes each)
    parameter VAR_OUT_WIDTH = 2*DATA_WIDTH,
    parameter IC_RAM_DEPTH = `IC_RAM_DEPTH,
    parameter IC_ADDR_WIDTH = `IC_ADDR_WIDTH,
    parameter WEIGHT_DEPTH = `WEIGHT_DEPTH,
    parameter WADDR_WIDTH = $clog2(WEIGHT_DEPTH),
    parameter BIAS_DEPTH = `BIAS_DEPTH,
    parameter BADDR_WIDTH = $clog2(BIAS_DEPTH),
    parameter WBANK_WIDTH = (PF > 1) ? $clog2(PF) : 1
)(
    input wire clk, rst_n,

    // High-level control
    input wire start_inference,
    output wire busy,
    output wire inference_done,

    // Network & Bayesian hyperparameters
    input wire [LAYER_CNT_WIDTH-1:0] total_layers_N,
    input wire [LAYER_CNT_WIDTH-1:0] bayesian_layers_B,
    input wire [SAMPLE_CNT_WIDTH-1:0] total_samples_S,

    // Layer descriptor table (host writes before start_inference)
    input wire desc_wr_en,
    input wire [LAYER_CNT_WIDTH-1:0] desc_wr_addr,
    input wire [`DESC_WIDTH-1:0] desc_wr_data,

    // Weight memory (resident weights of every layer)
    input wire weight_wr_en,
    input wire [WBANK_WIDTH-1:0] weight_wr_bank,
    input wire [WADDR_WIDTH-1:0] weight_wr_addr,
    input wire [(PC*DATA_WIDTH)-1:0] weight_wr_data,

    // Per-filter requantization parameters
    input wire qparam_wr_en,
    input wire [BADDR_WIDTH-1:0] qparam_wr_addr,
    input wire signed [QUANT_SCALE_WIDTH-1:0] qparam_wr_scale,
    input wire signed [QUANT_BIAS_WIDTH-1:0] qparam_wr_bias,

    // Per-layer weights-ready handshake
    input wire wready_set,
    input wire [LAYER_CNT_WIDTH-1:0] wready_layer,
    input wire wready_clear,

    // DRAM data ingress (AXI-stream style)
    input wire dram_data_valid,
    output wire dram_data_ready,
    input wire [(PC*DATA_WIDTH)-1:0] dram_data_in,

    // Stage 2 PRNG re-seeding
    input wire load_seed,
    input wire [`LFSR_WIDTH-1:0] seed_in,
    output wire sampler_ready,

    // UAMH Innovation 1: Uncertainty-Modulated Precision Storage
    input wire umps_en,
    input wire signed [`UMPS_THRESH_WIDTH-1:0] umps_thresh,

    // UAMH Innovation 3: Uncertainty-Tagged Cache Lines
    input wire utag_en,
    input wire signed [DATA_WIDTH-1:0] utag_zero_thresh,
    input wire [$clog2(PF*PV+1)-1:0] utag_high_count_th,

    // UAMH Innovation 2: Closed-Loop Early-Exit Sample Throttling
    input wire early_exit_en,
    input wire [`EARLY_EXIT_THRESH_WIDTH-1:0] early_exit_thresh,
    input wire [SAMPLE_CNT_WIDTH-1:0] early_exit_min_samples,

    // Bayesian reduction outputs (Stage 5)
    output wire [(PF*PV*DATA_WIDTH)-1:0] mean_prediction,
    output wire [(PF*PV*VAR_OUT_WIDTH)-1:0] uncertainty_score,
    output wire reduction_done,

    // Layer egress (to DRAM / inspection)
    output wire [(PF*PV*DATA_WIDTH)-1:0] layer_features_out,
    output wire layer_features_valid,
    input wire egress_stall,                   // pause compute: the egress buffer is nearly full
    output wire layer_done,
    output wire [LAYER_CNT_WIDTH-1:0] current_layer,
    output wire [SAMPLE_CNT_WIDTH-1:0] current_sample,
    output wire sc_overflow,

    // Per-layer performance counters (valid with perf_valid = layer_done)
    output reg perf_valid,
    output reg [LAYER_CNT_WIDTH-1:0] perf_layer,
    output reg [31:0] perf_ingress_cycles,
    output reg [31:0] perf_compute_cycles,
    output reg [31:0] perf_stall_cycles,
    output reg [31:0] perf_prefetch_cycles,

    // UMPS telemetry (compression ratio = ic_lines_cached x PF x PV / ic_bytes_used)
    output wire [IC_ADDR_WIDTH+1:0] ic_lines_cached,
    output wire [IC_ADDR_WIDTH+$clog2(PF*PV):0] ic_bytes_used,

    // U-Tagging spill egress and telemetry
    output wire [(PF*PV*DATA_WIDTH)-1:0] ic_spill_data,
    output wire ic_spill_valid,
    output wire [IC_ADDR_WIDTH+1:0] high_u_cached_count,
    output wire [IC_ADDR_WIDTH+1:0] low_u_bypassed_count,
    output wire [`UTAG_WIDTH-1:0] current_line_u_tag,

    // Early-exit telemetry
    output wire early_exit_triggered,
    output wire [SAMPLE_CNT_WIDTH-1:0] samples_executed,
    output wire eval_pending
);

    // Pipeline depth from a RAG read issue to the Stage 4 output:
    // BRAM(1) + MULT(1) + ADD(1) + ACC(1) + QUANT(1) + RELU(1) + POOL(1) + DROPOUT(1)
    // The drain adds margin for the IC write path (UMPS analyzer + packer).
    localparam PIPE_LATENCY = 8;
    localparam PIPE_DRAIN = PIPE_LATENCY + 4;
    localparam DRAIN_CNT_WIDTH = $clog2(PIPE_DRAIN + 1);
    localparam TL_W = 2*DIM_WIDTH;             // pixels / lines of one filter tile
    localparam MCNT_W = `MASK_FIFO_ADDR + 1;
    localparam [MCNT_W-1:0] MASK_FIFO_CAP = `MASK_FIFO_DEPTH;
    localparam LOG2_PF = $clog2(PF);
    localparam QROW_WIDTH = (BADDR_WIDTH > LOG2_PF) ? (BADDR_WIDTH - LOG2_PF) : 1;

    // Controller states
    localparam ST_WIDTH = 3;
    localparam [ST_WIDTH-1:0] S_IDLE = 0;
    localparam [ST_WIDTH-1:0] S_LAYER = 1;
    localparam [ST_WIDTH-1:0] S_INGRESS = 2;
    localparam [ST_WIDTH-1:0] S_ARM = 3;
    localparam [ST_WIDTH-1:0] S_COMPUTE = 4;
    localparam [ST_WIDTH-1:0] S_DRAIN = 5;
    localparam [ST_WIDTH-1:0] S_ADVANCE = 6;

    reg [ST_WIDTH-1:0] state;
    reg [DRAIN_CNT_WIDTH-1:0] drain_cnt;
    reg start_ingress_r, start_compute_r, replay_load_r, layer_done_r;
    reg ping_pong_sel;
    reg src_replay;

    // Stage 1 wires
    wire s1_dram_ready, s1_ingress_done, s1_ingress_busy;
    wire s1_re_b_valid, s1_window_done, s1_layer_done;
    wire s1_read_issue, s1_last_window;
    wire [WADDR_WIDTH-1:0] s1_w_addr;
    wire [TILE_CNT_WIDTH-1:0] s1_f_tile;
    wire [(PF*PV*PC*DATA_WIDTH)-1:0] pe_data_out;
    wire [(PF*PC*DATA_WIDTH)-1:0] wm_rd_data;
    wire [(PF*PV*PC*DATA_WIDTH)-1:0] pe_weight_out = wm_rd_data;

    // Stage 2 wires
    wire [PF-1:0] sampler_mask_out;
    wire sampler_mask_valid;
    wire sampler_mask_pop;
    wire [MCNT_W-1:0] sampler_mask_count;

    // Stage 3 wires
    wire [(PF*PV*DATA_WIDTH)-1:0] pe_features_out;
    wire pe_features_valid;
    wire [(PF*QUANT_SCALE_WIDTH)-1:0] qp_scale_vec;
    wire [(PF*QUANT_BIAS_WIDTH)-1:0] qp_bias_vec;

    // Stage 4 wires
    wire [(PF*PV*DATA_WIDTH)-1:0] stage4_features_out;
    wire stage4_valid_out;
    wire [(PF*PV*DATA_WIDTH)-1:0] premask_features;
    wire premask_valid;
    wire stage4_mask_pop;
    wire [(PF*PV*DATA_WIDTH)-1:0] sc_rd_data;

    // Stage 5 wires
    wire s5_busy, s5_ic_write_en, s5_ic_read_en, s5_bypass, s5_mcd_en, s5_is_final;
    wire s5_input_masked;
    wire s5_eval_pending;
    wire [SAMPLE_CNT_WIDTH-1:0] s5_sample_idx;
    wire [LAYER_CNT_WIDTH-1:0] s5_layer_idx;
    wire [(PF*PV*DATA_WIDTH)-1:0] replay_features;
    wire replay_valid, replay_mask_pop;
    wire ic_full;

    //--------------------------------------------------------------------------
    // Layer descriptor table and the descriptor of the running layer
    //--------------------------------------------------------------------------
    wire [`DESC_WIDTH-1:0] desc_rd;
    wire [`DESC_WIDTH-1:0] desc_next;          // descriptor of layer_idx + 1 (prefetch)
    wire [LAYER_CNT_WIDTH-1:0] next_layer_idx = s5_layer_idx + 1'b1;
    reg  [`DESC_WIDTH-1:0] cur;

    layer_desc_table #(
        .LAYER_CNT_WIDTH(LAYER_CNT_WIDTH),
        .DESC_WIDTH(`DESC_WIDTH)
    ) u_desc (
        .clk(clk),
        .wr_en(desc_wr_en),
        .wr_addr(desc_wr_addr),
        .wr_data(desc_wr_data),
        .rd_addr_a(s5_layer_idx),
        .rd_data_a(desc_rd),
        .rd_addr_b(next_layer_idx),
        .rd_data_b(desc_next)
    );

    // Fields of the running layer (zero-extended / truncated to RTL widths)
    wire [DIM_WIDTH-1:0] cur_H_in = cur[`DESC_H_IN +: `DESC_DIM_W];
    wire [DIM_WIDTH-1:0] cur_W_in = cur[`DESC_W_IN +: `DESC_DIM_W];
    wire [DIM_WIDTH-1:0] cur_H_out = cur[`DESC_H_OUT +: `DESC_DIM_W];
    wire [DIM_WIDTH-1:0] cur_W_out = cur[`DESC_W_OUT +: `DESC_DIM_W];
    wire [TILE_CNT_WIDTH-1:0] cur_C_tiles = cur[`DESC_C_TILES +: `DESC_TILE_W];
    wire [TILE_CNT_WIDTH-1:0] cur_F_tiles = cur[`DESC_F_TILES +: `DESC_TILE_W];
    wire [KERNEL_DIM_WIDTH-1:0] cur_KH = cur[`DESC_KH +: `DESC_K_W];
    wire [KERNEL_DIM_WIDTH-1:0] cur_KW = cur[`DESC_KW +: `DESC_K_W];
    wire [STRIDE_WIDTH-1:0] cur_stride = cur[`DESC_STRIDE +: `DESC_STRIDE_W];
    wire [PAD_WIDTH-1:0] cur_pad_t = cur[`DESC_PAD_T +: `DESC_PAD_W];
    wire [PAD_WIDTH-1:0] cur_pad_l = cur[`DESC_PAD_L +: `DESC_PAD_W];
    wire [WADDR_WIDTH-1:0] cur_w_base = cur[`DESC_W_BASE +: `DESC_ADDR_W];
    wire [BADDR_WIDTH-1:0] cur_b_base = cur[`DESC_B_BASE +: `DESC_ADDR_W];
    wire [QUANT_SHIFT_WIDTH-1:0] cur_shift = cur[`DESC_SHIFT +: `DESC_SHIFT_W];
    wire cur_relu_in = cur[`DESC_RELU_IN];
    wire cur_relu_out = cur[`DESC_RELU_OUT];
    wire [POOL_MODE_WIDTH-1:0] cur_pool = cur[`DESC_POOL +: 2];
    wire cur_sc_add = cur[`DESC_SC_ADD];
    wire cur_sc_write = cur[`DESC_SC_WRITE];
    wire cur_egress = cur[`DESC_EGRESS];
    wire desc_reuse = desc_rd[`DESC_REUSE];

    // Ingress geometry is latched when an ingress starts
    reg [DIM_WIDTH-1:0] ing_H, ing_W;
    reg [TILE_CNT_WIDTH-1:0] ing_C_tiles;

    // D8: one mask word per filter tile and per MC sample. A layer starts only
    // when the FIFO holds the masks it needs (capped at the FIFO size: the
    // sampler makes a word in PF cycles, much faster than a tile is computed).
    wire [TILE_CNT_WIDTH-1:0] desc_C_tiles = desc_rd[`DESC_C_TILES +: `DESC_TILE_W];
    function [MCNT_W-1:0] need_masks(input [TILE_CNT_WIDTH-1:0] tiles);
        need_masks = (tiles > MASK_FIFO_CAP) ? MASK_FIFO_CAP : tiles;
    endfunction
    wire replay_masks_ok = (sampler_mask_count >= need_masks(desc_C_tiles));
    wire layer_masks_ok = (sampler_mask_count >= need_masks(cur_F_tiles));

    // Weights-ready flags, one per layer (host sets them after writing weights)
    reg [(1<<LAYER_CNT_WIDTH)-1:0] wready;
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            wready <= {(1<<LAYER_CNT_WIDTH){1'b0}};
        end else if(wready_clear) begin
            wready <= {(1<<LAYER_CNT_WIDTH){1'b0}};
        end else if(wready_set) begin
            wready[wready_layer] <= 1'b1;
        end
    end
    wire layer_weights_ok = wready[s5_layer_idx];

    // Prefetch of the next layer's input during this layer's compute: only for
    // DRAM-fed layers marked prefetch, not reuse, inside the same sample
    reg pf_issued;                             // next layer's ingress already started
    reg ing_complete;                          // last started ingress has finished
    wire next_prefetch = desc_next[`DESC_PREFETCH] && !desc_next[`DESC_REUSE] &&
                         (s5_layer_idx < total_layers_N) && !src_replay;

    //--------------------------------------------------------------------------
    // Layer-level Controller
    //--------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state <= S_IDLE;
            drain_cnt <= {DRAIN_CNT_WIDTH{1'b0}};
            start_ingress_r <= 1'b0;
            start_compute_r <= 1'b0;
            replay_load_r <= 1'b0;
            layer_done_r <= 1'b0;
            ping_pong_sel <= 1'b0;
            src_replay <= 1'b0;
            cur <= {`DESC_WIDTH{1'b0}};
            ing_H <= {DIM_WIDTH{1'b0}};
            ing_W <= {DIM_WIDTH{1'b0}};
            ing_C_tiles <= {TILE_CNT_WIDTH{1'b0}};
            pf_issued <= 1'b0;
            ing_complete <= 1'b0;
        end else begin
            if(s1_ingress_done) begin
                ing_complete <= 1'b1;
            end
            start_ingress_r <= 1'b0;
            start_compute_r <= 1'b0;
            replay_load_r <= 1'b0;
            layer_done_r <= 1'b0;

            case(state)
                S_IDLE: begin
                    // Stage 5 latches the configuration on the same edge
                    pf_issued <= 1'b0;
                    if(start_inference && !s5_busy) begin
                        state <= S_LAYER;
                    end
                end
                S_LAYER: begin
                    if(!s5_busy) begin
                        state <= S_IDLE;
                    end else if(!s5_eval_pending && (!s5_ic_read_en || replay_masks_ok)) begin
                        // An early-exit decision pending blocks the next sample's layer
                        cur <= desc_rd;
                        if(!pf_issued) begin
                            ing_H <= desc_rd[`DESC_H_IN +: `DESC_DIM_W];
                            ing_W <= desc_rd[`DESC_W_IN +: `DESC_DIM_W];
                            ing_C_tiles <= desc_rd[`DESC_C_TILES +: `DESC_TILE_W];
                        end
                        src_replay <= s5_ic_read_en;
                        if(pf_issued) begin
                            // Input already (being) loaded during the previous layer
                            pf_issued <= 1'b0;
                            state <= S_INGRESS;
                        end else if(desc_reuse && !s5_ic_read_en) begin
                            // Same input as the previous layer: read the same bank again
                            state <= S_ARM;
                        end else begin
                            // Layer N-B+1 of samples 2..S is fed from the IC buffer
                            replay_load_r <= s5_ic_read_en;
                            start_ingress_r <= 1'b1;
                            ing_complete <= 1'b0;
                            state <= S_INGRESS;
                        end
                    end
                end
                S_INGRESS: begin
                    if(s1_ingress_done || ing_complete) begin
                        state <= S_ARM;
                    end
                end
                S_ARM: begin
                    // Need the layer's weights, and one mask per filter tile in the
                    // FIFO before an MCD layer computes
                    if(layer_weights_ok && (!s5_mcd_en || layer_masks_ok)) begin
                        if(!cur[`DESC_REUSE] || src_replay) begin
                            ping_pong_sel <= ~ping_pong_sel; // read the bank just written
                        end
                        start_compute_r <= 1'b1;
                        state <= S_COMPUTE;
                    end
                end
                S_COMPUTE: begin
                    // Start loading the next layer into the free bank
                    if(!pf_issued && next_prefetch && !s1_ingress_busy && !start_ingress_r) begin
                        ing_H <= desc_next[`DESC_H_IN +: `DESC_DIM_W];
                        ing_W <= desc_next[`DESC_W_IN +: `DESC_DIM_W];
                        ing_C_tiles <= desc_next[`DESC_C_TILES +: `DESC_TILE_W];
                        start_ingress_r <= 1'b1;
                        ing_complete <= 1'b0;
                        pf_issued <= 1'b1;
                    end
                    if(s1_layer_done) begin
                        drain_cnt <= {DRAIN_CNT_WIDTH{1'b0}};
                        state <= S_DRAIN;
                    end
                end
                S_DRAIN: begin
                    // Let the last window reach Stage 4/5 before advancing the layer
                    if(drain_cnt == PIPE_DRAIN-1) begin
                        layer_done_r <= 1'b1;
                        state <= S_ADVANCE;
                    end else begin
                        drain_cnt <= drain_cnt + 1'b1;
                    end
                end
                S_ADVANCE: begin
                    // Stage 5 updates its layer/sample on this edge
                    state <= S_LAYER;
                end
                default: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end

    assign busy = (state != S_IDLE);
    assign eval_pending = s5_eval_pending;
    assign layer_done = layer_done_r;
    assign current_layer = s5_layer_idx;
    assign current_sample = s5_sample_idx;

    //--------------------------------------------------------------------------
    // Per-layer cycle counters, from the cycle the layer is entered (S_LAYER)
    // to its layer_done:
    //   ingress  : cycles waiting for the layer's input (S_INGRESS), i.e. the
    //              ingress time that was not hidden by prefetch
    //   compute  : compute and pipeline drain (S_COMPUTE, S_DRAIN)
    //   stall    : waiting for a descriptor slot, masks, weights or an
    //              early-exit decision (S_LAYER, S_ARM)
    //   prefetch : cycles of this layer's compute during which the next
    //              layer's input was being loaded (hidden ingress)
    //--------------------------------------------------------------------------
    reg [31:0] pc_ing, pc_comp, pc_stall, pc_pf;
    wire layer_last_cycle = (state == S_DRAIN) && (drain_cnt == PIPE_DRAIN-1);
    wire in_compute = (state == S_COMPUTE) || (state == S_DRAIN);
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            pc_ing <= 32'd0; pc_comp <= 32'd0; pc_stall <= 32'd0; pc_pf <= 32'd0;
            perf_valid <= 1'b0;
            perf_layer <= {LAYER_CNT_WIDTH{1'b0}};
            perf_ingress_cycles <= 32'd0;
            perf_compute_cycles <= 32'd0;
            perf_stall_cycles <= 32'd0;
            perf_prefetch_cycles <= 32'd0;
        end else begin
            perf_valid <= 1'b0;
            if(layer_last_cycle) begin
                perf_valid <= 1'b1;
                perf_layer <= s5_layer_idx;
                perf_ingress_cycles <= pc_ing;
                perf_compute_cycles <= pc_comp + 1'b1;
                perf_stall_cycles <= pc_stall;
                perf_prefetch_cycles <= pc_pf + (s1_ingress_busy ? 1'b1 : 1'b0);
                pc_ing <= 32'd0; pc_comp <= 32'd0; pc_stall <= 32'd0; pc_pf <= 32'd0;
            end else begin
                if(state == S_INGRESS) pc_ing <= pc_ing + 1'b1;
                if(in_compute) pc_comp <= pc_comp + 1'b1;
                if((state == S_LAYER && s5_busy) || state == S_ARM) pc_stall <= pc_stall + 1'b1;
                if(in_compute && s1_ingress_busy) pc_pf <= pc_pf + 1'b1;
            end
        end
    end

    //--------------------------------------------------------------------------
    // D13: inverted-dropout rescale. A layer whose input was masked (keep
    // probability 2^-N_LFSR) multiplies its accumulator by 2^N_LFSR, folded into
    // the requantizer as a smaller shift. The bias term is not rescaled because
    // the quantizer adds bias << shift before shifting. The host must keep
    // quant_shift >= N_LFSR on such layers (otherwise the shift is clamped to 0).
    //--------------------------------------------------------------------------
    localparam [QUANT_SHIFT_WIDTH-1:0] KEEP_SHIFT = `N_LFSR;
    wire [QUANT_SHIFT_WIDTH-1:0] quant_shift_eff =
        !s5_input_masked ? cur_shift :
        (cur_shift >= KEEP_SHIFT) ? (cur_shift - KEEP_SHIFT) : {QUANT_SHIFT_WIDTH{1'b0}};

    //--------------------------------------------------------------------------
    // Ingress source: DRAM, or the IC replay stream for layer N-B+1 (samples 2..S)
    //--------------------------------------------------------------------------
    wire ing_valid = src_replay ? replay_valid : dram_data_valid;
    wire [(PC*DATA_WIDTH)-1:0] ing_data = src_replay ? replay_features[(PC*DATA_WIDTH)-1:0] : dram_data_in;
    wire ic_rd_req = s1_dram_ready && src_replay;

    // In a replay layer the DRAM bus only carries spilled lines back to Stage 5
    wire s5_spill_req;
    assign dram_data_ready = src_replay ? s5_spill_req : s1_dram_ready;

    //--------------------------------------------------------------------------
    // Per-filter scale / bias: the filter tile of each read is delayed three
    // cycles and the registered memory read lands with the accumulator result
    //--------------------------------------------------------------------------
    reg [TILE_CNT_WIDTH-1:0] f_tile_d1, f_tile_d2, f_tile_d3;
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            f_tile_d1 <= {TILE_CNT_WIDTH{1'b0}};
            f_tile_d2 <= {TILE_CNT_WIDTH{1'b0}};
            f_tile_d3 <= {TILE_CNT_WIDTH{1'b0}};
        end else begin
            f_tile_d1 <= s1_f_tile;
            f_tile_d2 <= f_tile_d1;
            f_tile_d3 <= f_tile_d2;
        end
    end
    wire [QROW_WIDTH-1:0] qp_row = (cur_b_base >> LOG2_PF) + f_tile_d3;

    quant_param_memory #(
        .PF(PF),
        .QUANT_SCALE_WIDTH(QUANT_SCALE_WIDTH),
        .QUANT_BIAS_WIDTH(QUANT_BIAS_WIDTH),
        .BIAS_DEPTH(BIAS_DEPTH),
        .BADDR_WIDTH(BADDR_WIDTH)
    ) u_qparams (
        .clk(clk),
        .wr_en(qparam_wr_en),
        .wr_addr(qparam_wr_addr),
        .wr_scale(qparam_wr_scale),
        .wr_bias(qparam_wr_bias),
        .rd_en(1'b1),
        .rd_row(qp_row),
        .scale_vec(qp_scale_vec),
        .bias_vec(qp_bias_vec)
    );

    //--------------------------------------------------------------------------
    // D8: per-filter-tile mask strobe. Outputs leave Stage 4 in (f_tile, h, w)
    // order, so the first pooled pixel of each tile pops a fresh mask word.
    //--------------------------------------------------------------------------
    wire cur_pooling = (cur_pool == `POOL_MODE_MAX) || (cur_pool == `POOL_MODE_AVG);
    wire [TL_W-1:0] tile_pixels = cur_pooling ? ((cur_H_out >> 1) * (cur_W_out >> 1)) : (cur_H_out * cur_W_out);
    reg [TL_W-1:0] tile_pix_cnt;
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            tile_pix_cnt <= {TL_W{1'b0}};
        end else if(start_compute_r) begin
            tile_pix_cnt <= {TL_W{1'b0}};
        end else if(premask_valid) begin
            tile_pix_cnt <= (tile_pix_cnt == tile_pixels - 1'b1) ? {TL_W{1'b0}} : tile_pix_cnt + 1'b1;
        end
    end
    wire stage4_mask_load = premask_valid && (tile_pix_cnt == {TL_W{1'b0}});

    // Lines per channel tile of the replayed (cached) map
    wire [TL_W-1:0] replay_tile_lines = ing_H * ing_W;

    //--------------------------------------------------------------------------
    // D7: shortcut buffer. An sc_write layer stores its output beats; the
    // sc_add layer of the same block reads them back in the same order.
    //--------------------------------------------------------------------------
    sc_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .PF(PF),
        .PV(PV),
        .SC_DEPTH(SC_DEPTH)
    ) u_sc_buf (
        .clk(clk),
        .rst_n(rst_n),
        .wr_restart(start_compute_r && cur_sc_write),
        .wr_en(stage4_valid_out && cur_sc_write),
        .wr_data(stage4_features_out),
        .rd_restart(start_compute_r && cur_sc_add),
        .rd_next(pe_features_valid && cur_sc_add),
        .rd_data(sc_rd_data),
        .wr_count(),
        .overflow(sc_overflow)
    );

    // Stage 2 FIFO pops: replay dropout during replay ingress, Stage 4 otherwise
    assign sampler_mask_pop = (src_replay && (state == S_INGRESS)) ? replay_mask_pop : stage4_mask_pop;

    //--------------------------------------------------------------------------
    // STAGE 1: Smart Data Buffer & Weight Memory
    //--------------------------------------------------------------------------
    smart_data_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .RAM_DEPTH(RAM_DEPTH),
        .ADDR_WIDTH(ADDR_WIDTH),
        .DIM_WIDTH(DIM_WIDTH),
        .TILE_CNT_WIDTH(TILE_CNT_WIDTH),
        .KERNEL_DIM_WIDTH(KERNEL_DIM_WIDTH),
        .STRIDE_WIDTH(STRIDE_WIDTH),
        .PAD_WIDTH(PAD_WIDTH),
        .WADDR_WIDTH(WADDR_WIDTH),
        .PC(PC),
        .PV(PV),
        .PF(PF)
    ) u_stage1_data (
        .clk(clk),
        .rst_n(rst_n),
        .ping_pong_sel(ping_pong_sel),
        .start_ingress(start_ingress_r),
        .ing_H(ing_H),
        .ing_W(ing_W),
        .ing_C_tiles(ing_C_tiles),
        .dram_valid(ing_valid),
        .dram_data_in(ing_data),
        .dram_ready(s1_dram_ready),
        .ingress_done(s1_ingress_done),
        .ingress_busy(s1_ingress_busy),
        .start_compute(start_compute_r),
        .stall(egress_stall),
        .H_in(cur_H_in),
        .W_in(cur_W_in),
        .C_tiles(cur_C_tiles),
        .H_out(cur_H_out),
        .W_out(cur_W_out),
        .F_tiles(cur_F_tiles),
        .KH(cur_KH),
        .KW(cur_KW),
        .stride(cur_stride),
        .pad_top(cur_pad_t),
        .pad_left(cur_pad_l),
        .w_base(cur_w_base),
        .relu_in(cur_relu_in),
        .re_b_valid(s1_re_b_valid),
        .window_done(s1_window_done),
        .layer_done(s1_layer_done),
        .read_issue(s1_read_issue),
        .last_window(s1_last_window),
        .w_addr(s1_w_addr),
        .f_tile(s1_f_tile),
        .pe_data_out(pe_data_out)
    );

    weight_memory #(
        .DATA_WIDTH(DATA_WIDTH),
        .PC(PC),
        .PF(PF),
        .WEIGHT_DEPTH(WEIGHT_DEPTH),
        .WADDR_WIDTH(WADDR_WIDTH),
        .BANK_SEL_WIDTH(WBANK_WIDTH)
    ) u_weights (
        .clk(clk),
        .wr_en(weight_wr_en),
        .wr_bank(weight_wr_bank),
        .wr_addr(weight_wr_addr),
        .wr_data(weight_wr_data),
        .rd_en(s1_read_issue),
        .rd_addr(s1_w_addr),
        .rd_data(wm_rd_data)
    );

    //--------------------------------------------------------------------------
    // STAGE 2: Bernoulli Sampler (runs in the background, pauses when full)
    //--------------------------------------------------------------------------
    bernoulli_sampler #(
        .PF(PF),
        .LFSR_WIDTH(`LFSR_WIDTH),
        .N_LFSR(`N_LFSR),
        .FIFO_DEPTH(`MASK_FIFO_DEPTH),
        .FIFO_ADDR(`MASK_FIFO_ADDR)
    ) u_stage2 (
        .clk(clk),
        .rst_n(rst_n),
        .sampler_en(1'b1),
        .load_seed(load_seed),
        .seed_in(seed_in),
        .mask_pop(sampler_mask_pop),
        .mask_out(sampler_mask_out),
        .mask_valid(sampler_mask_valid),
        .mask_empty(),
        .mask_full(),
        .mask_count(sampler_mask_count),
        .sampler_ready(sampler_ready)
    );

    //--------------------------------------------------------------------------
    // STAGE 3: Processing Engine
    //--------------------------------------------------------------------------
    processing_engine #(
        .DATA_WIDTH(DATA_WIDTH),
        .PC(PC),
        .PF(PF),
        .PV(PV),
        .QUANT_SCALE_WIDTH(QUANT_SCALE_WIDTH),
        .QUANT_SHIFT_WIDTH(QUANT_SHIFT_WIDTH),
        .QUANT_BIAS_WIDTH(QUANT_BIAS_WIDTH)
    ) u_stage3 (
        .clk(clk),
        .rst_n(rst_n),
        .valid_in(s1_re_b_valid),
        .window_done(s1_window_done),
        .relu_en(cur_relu_out),
        .pe_data_in(pe_data_out),
        .pe_weight_in(pe_weight_out),
        .quant_scale(qp_scale_vec),
        .quant_shift(quant_shift_eff),
        .quant_bias(qp_bias_vec),
        .pe_features_out(pe_features_out),
        .features_valid(pe_features_valid)
    );

    //--------------------------------------------------------------------------
    // STAGE 4: Functional Engine (SC -> Pool -> Dropout)
    //--------------------------------------------------------------------------
    functional_engine #(
        .DATA_WIDTH(DATA_WIDTH),
        .PC(PC),
        .PF(PF),
        .PV(PV),
        .POOL_MODE_WIDTH(POOL_MODE_WIDTH),
        .DIM_WIDTH(DIM_WIDTH),
        .MAX_POOL_W(MAX_POOL_W)
    ) u_stage4 (
        .clk(clk),
        .rst_n(rst_n),
        .valid_in(pe_features_valid),
        .sc_en(cur_sc_add),
        .pool_mode(cur_pool),
        .layer_start(start_compute_r),
        .pool_width(cur_W_out),
        .mcd_en(s5_mcd_en),
        .conv_features_in(pe_features_out),
        .sc_features_in(sc_rd_data),
        .mask_in(sampler_mask_out),
        .mask_valid(sampler_mask_valid),
        .mask_load(stage4_mask_load),
        .mask_pop(stage4_mask_pop),
        .stage4_features_out(stage4_features_out),
        .stage4_valid_out(stage4_valid_out),
        .premask_features_out(premask_features),
        .premask_valid_out(premask_valid)
    );

    assign layer_features_out = stage4_features_out;
    assign layer_features_valid = stage4_valid_out && cur_egress;

    //--------------------------------------------------------------------------
    // STAGE 5: Cache & Reduction Engine
    //--------------------------------------------------------------------------
    cache_reduction_engine #(
        .DATA_WIDTH(DATA_WIDTH),
        .PF(PF),
        .PV(PV),
        .LAYER_CNT_WIDTH(LAYER_CNT_WIDTH),
        .SAMPLE_CNT_WIDTH(SAMPLE_CNT_WIDTH),
        .IC_RAM_DEPTH(IC_RAM_DEPTH),
        .IC_ADDR_WIDTH(IC_ADDR_WIDTH),
        .VAR_OUT_WIDTH(VAR_OUT_WIDTH),
        .DIR_DEPTH(RAM_DEPTH)
    ) u_stage5 (
        .clk(clk),
        .rst_n(rst_n),
        .start_inference(start_inference),
        .layer_done(layer_done_r),
        .total_layers_N(total_layers_N),
        .bayesian_layers_B(bayesian_layers_B),
        .total_samples_S(total_samples_S),
        .premask_features_in(premask_features),
        .premask_valid_in(premask_valid),
        .stage4_features_in(stage4_features_out),
        .stage4_valid_in(stage4_valid_out),
        .ic_rd_req(ic_rd_req),
        .replay_mask_load(replay_load_r),
        .replay_tile_lines(replay_tile_lines),
        .mask_in(sampler_mask_out),
        .mask_valid(sampler_mask_valid),
        .replay_mask_pop(replay_mask_pop),
        .replay_features(replay_features),
        .replay_valid(replay_valid),
        .ic_word_count(ic_lines_cached),
        .ic_byte_count(ic_bytes_used),
        .ic_full(ic_full),
        .umps_en(umps_en),
        .umps_thresh(umps_thresh),
        .utag_en(utag_en),
        .utag_zero_thresh(utag_zero_thresh),
        .utag_high_count_th(utag_high_count_th),
        .spill_features(ic_spill_data),
        .spill_valid(ic_spill_valid),
        .spill_req(s5_spill_req),
        .spill_ret_features(dram_data_in[(PF*PV*DATA_WIDTH)-1:0]),
        .spill_ret_valid(src_replay && dram_data_valid),
        .high_u_cached_count(high_u_cached_count),
        .low_u_bypassed_count(low_u_bypassed_count),
        .current_line_u_tag(current_line_u_tag),
        .early_exit_en(early_exit_en),
        .early_exit_thresh(early_exit_thresh),
        .early_exit_min_samples(early_exit_min_samples),
        .eval_pending(s5_eval_pending),
        .early_exit_triggered(early_exit_triggered),
        .samples_executed(samples_executed),
        .sample_idx(s5_sample_idx),
        .layer_idx(s5_layer_idx),
        .busy(s5_busy),
        .ic_write_en(s5_ic_write_en),
        .ic_read_en(s5_ic_read_en),
        .bypass_feature_extractor(s5_bypass),
        .mcd_en(s5_mcd_en),
        .layer_input_masked(s5_input_masked),
        .is_final_layer(s5_is_final),
        .inference_done(inference_done),
        .mean_prediction(mean_prediction),
        .uncertainty_score(uncertainty_score),
        .reduction_done(reduction_done)
    );

endmodule
