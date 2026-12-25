//==============================================================================
// Module: bcnn_axi_top.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: AXI wrapper - Top level for a Zynq UltraScale+ block design
//------------------------------------------------------------------------------
// Purpose:
//   Connects bcnn_top to the ARM processor. Control, settings and results go
//   through one AXI4-Lite port; weights, frames and layer outputs go through
//   AXI4-Stream ports that an AXI DMA reads and writes.
//
// Interfaces:
//   - s_axi_*       : AXI4-Lite slave, 32-bit data, 4 KB (register map below).
//   - s_axis_*      : input stream, PC bytes per beat. STREAM_MODE selects
//                     whether the beats are layer inputs or weights.
//   - m_axis_out_*  : layer outputs, PF bytes per beat, one packet per layer
//                     that has its egress flag set.
//   - m_axis_spill_*: cache lines that U-Tagging sends to memory, one packet
//                     per caching layer. Tie tready to 1 if U-Tagging is off.
//   - irq           : high while an enabled interrupt is pending.
//
// Register map (byte address; RW unless noted; every write is 32 bits wide):
//   0x000 CTRL         write 1 to: [0] start, [1] clear all weights-ready flags,
//                      [2] load SEED into the sampler, [3] empty the output
//                      buffers and clear their error flags (only when not busy)
//   0x004 STATUS  (RO) [0] busy, [1] results valid, [2] sampler ready,
//                      [3] early exit taken, [4] waiting for the exit decision,
//                      [8] shortcut buffer overflow, [9] output buffer overflow,
//                      [10] spill buffer overflow
//   0x008 IRQ_EN       [0] inference finished
//   0x00C IRQ_STAT     [0] inference finished, write 1 to clear
//   0x010 NET_CFG      [5:0] layers N, [13:8] Bayesian layers B, [22:16] samples S
//   0x014 UAMH_CFG     [0] UMPS on, [1] U-Tagging on, [2] early exit on,
//                      [15:8] UMPS threshold, [23:16] U-Tag zero threshold,
//                      [31:24] U-Tag high count
//   0x018 EXIT_CFG     [15:0] tolerance epsilon, [22:16] minimum samples
//   0x01C STREAM_MODE  [0] 0 = layer inputs, 1 = weights
//   0x020 WEIGHT_ROW   first weight row of the next weight transfer. A row is
//                      PF beats, filter 0 first; the row then counts up.
//   0x024 WREADY       write a layer number: its weights are loaded
//   0x028 WEIGHT_CNT (RO) weight beats received since WEIGHT_ROW was written
//   0x02C IN_CNT     (RO) input beats received since start
//   0x030 OUT_CNT    (RO) layer output beats produced since start
//   0x034 SPILL_CNT  (RO) spilled lines produced since start
//   0x040-0x04C SEED   128-bit sampler seed, lowest word first
//   0x050-0x060 DESC   160-bit layer descriptor, lowest word first
//   0x064 DESC_COMMIT  write a layer number: store DESC for that layer
//   0x070 QP_ADDR      first scale / bias entry to write
//   0x074 QP_SCALE     scale of the next entry
//   0x078 QP_BIAS      bias of the next entry; stores it and adds 1 to QP_ADDR
//   0x080 POSITION   (RO) [5:0] current layer, [14:8] current sample
//   0x084 SAMPLES    (RO) samples executed
//   0x088 IC_LINES, 0x08C IC_BYTES, 0x090 HIGH_U_CACHED, 0x094 LOW_U_BYPASSED (RO)
//   0x098 CYCLES     (RO) clock cycles of the last inference
//   0x0FC ID         (RO) [7:0] PC, [15:8] PF, [31:16] version
//   0x100 + 4k MEAN  (RO) four signed bytes per word, channel 0 lowest
//   0x180 + 4k VAR   (RO) two 16-bit variances per word, channel 0 lowest
//   0x400 + 16*layer (RO) cycle counters of the layer's last run: ingress,
//                      compute, stall, prefetch
//
// Description:
//   Settings must not change while the accelerator is busy. When an output
//   buffer is nearly full, compute pauses (egress_stall), so a slow or late DMA
//   costs time but never data. Weights and layer inputs share one stream:
//   after a weight transfer, wait until WEIGHT_CNT shows every beat before
//   switching STREAM_MODE back to layer inputs.
//   Constraints: PV = 1, PC = PF <= 64, stream widths PC x 8 and PF x 8 bits.
//==============================================================================

`include "bcnn_pkg.vh"

module bcnn_axi_top #(
    parameter PC = `PC,
    parameter PF = `PF,
    parameter RAM_DEPTH = `RAM_DEPTH,
    parameter WEIGHT_DEPTH = `WEIGHT_DEPTH,
    parameter BIAS_DEPTH = `BIAS_DEPTH,
    parameter SC_DEPTH = `SC_DEPTH,
    parameter MAX_POOL_W = `MAX_POOL_W,
    parameter IC_RAM_DEPTH = `IC_RAM_DEPTH,
    parameter IC_ADDR_WIDTH = `IC_ADDR_WIDTH,
    parameter OUT_FIFO_DEPTH = 512,
    parameter SPILL_FIFO_DEPTH = 512
)(
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:s_axis:m_axis_out:m_axis_spill, ASSOCIATED_RESET aresetn" *)
    input wire aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input wire aresetn,

    // AXI4-Lite control
    input wire [11:0] s_axi_awaddr,
    input wire [2:0] s_axi_awprot,
    input wire s_axi_awvalid,
    output wire s_axi_awready,
    input wire [31:0] s_axi_wdata,
    input wire [3:0] s_axi_wstrb,
    input wire s_axi_wvalid,
    output wire s_axi_wready,
    output wire [1:0] s_axi_bresp,
    output reg s_axi_bvalid,
    input wire s_axi_bready,
    input wire [11:0] s_axi_araddr,
    input wire [2:0] s_axi_arprot,
    input wire s_axi_arvalid,
    output wire s_axi_arready,
    output reg [31:0] s_axi_rdata,
    output wire [1:0] s_axi_rresp,
    output reg s_axi_rvalid,
    input wire s_axi_rready,

    // Layer inputs and weights
    input wire [(PC*8)-1:0] s_axis_tdata,
    input wire s_axis_tvalid,
    input wire s_axis_tlast,
    output wire s_axis_tready,

    // Layer outputs
    output wire [(PF*8)-1:0] m_axis_out_tdata,
    output wire [PF-1:0] m_axis_out_tkeep,
    output wire m_axis_out_tvalid,
    output wire m_axis_out_tlast,
    input wire m_axis_out_tready,

    // U-Tagging spilled lines
    output wire [(PF*8)-1:0] m_axis_spill_tdata,
    output wire [PF-1:0] m_axis_spill_tkeep,
    output wire m_axis_spill_tvalid,
    output wire m_axis_spill_tlast,
    input wire m_axis_spill_tready,

    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire irq
);

    localparam [15:0] VERSION = 16'h0001;
    localparam LW = `LAYER_CNT_WIDTH;
    localparam SW = `SAMPLE_CNT_WIDTH;
    localparam WAW = $clog2(WEIGHT_DEPTH);
    localparam BAW = $clog2(BIAS_DEPTH);
    localparam WBW = (PF > 1) ? $clog2(PF) : 1;
    localparam HCW = $clog2(PF+1);
    localparam VW = 2*`DATA_WIDTH;

    //--------------------------------------------------------------------------
    // AXI4-Lite handshake: address and data are taken together, one at a time
    //--------------------------------------------------------------------------
    wire wr_fire = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid;
    wire rd_fire = s_axi_arvalid && !s_axi_rvalid;
    assign s_axi_awready = wr_fire;
    assign s_axi_wready = wr_fire;
    assign s_axi_arready = rd_fire;
    assign s_axi_bresp = 2'b00;
    assign s_axi_rresp = 2'b00;

    wire [9:0] wr_word = s_axi_awaddr[11:2];
    wire [9:0] rd_word = s_axi_araddr[11:2];
    wire [31:0] wd = s_axi_wdata;

    //--------------------------------------------------------------------------
    // Registers
    //--------------------------------------------------------------------------
    reg start_r, wready_clear_r, load_seed_r, flush_r;
    reg irq_en, irq_stat;
    reg [LW-1:0] cfg_N, cfg_B;
    reg [SW-1:0] cfg_S;
    reg umps_en, utag_en, early_exit_en;
    reg [7:0] umps_thresh, utag_zero_thresh, utag_high_count;
    reg [15:0] exit_thresh;
    reg [SW-1:0] exit_min;
    reg weight_mode;
    reg [127:0] seed;
    reg [159:0] desc;
    reg desc_wr_en, qparam_wr_en, wready_set;
    reg [LW-1:0] desc_wr_addr, wready_layer;
    reg [BAW-1:0] qp_addr, qparam_wr_addr;
    reg [15:0] qp_scale;
    reg [31:0] qp_bias;
    reg weight_restart;
    reg [WAW-1:0] weight_first_row;

    wire busy, reduction_done;
    wire finished = reduction_done && !busy;
    reg finished_d;

    always @(posedge aclk or negedge aresetn) begin
        if(!aresetn) begin
            s_axi_bvalid <= 1'b0;
            start_r <= 1'b0; wready_clear_r <= 1'b0; load_seed_r <= 1'b0; flush_r <= 1'b0;
            irq_en <= 1'b0; irq_stat <= 1'b0; finished_d <= 1'b0;
            cfg_N <= {LW{1'b0}}; cfg_B <= {LW{1'b0}}; cfg_S <= {SW{1'b0}};
            umps_en <= 1'b0; utag_en <= 1'b0; early_exit_en <= 1'b0;
            umps_thresh <= `UMPS_DEFAULT_THRESH;
            utag_zero_thresh <= `UTAG_ZERO_THRESH;
            utag_high_count <= PF/4;
            exit_thresh <= `DEFAULT_EXIT_THRESH;
            exit_min <= `MIN_SAMPLES_EXIT;
            weight_mode <= 1'b0;
            seed <= 128'd0;
            desc <= 160'd0;
            desc_wr_en <= 1'b0; desc_wr_addr <= {LW{1'b0}};
            wready_set <= 1'b0; wready_layer <= {LW{1'b0}};
            qparam_wr_en <= 1'b0; qparam_wr_addr <= {BAW{1'b0}};
            qp_addr <= {BAW{1'b0}}; qp_scale <= 16'd0; qp_bias <= 32'd0;
            weight_restart <= 1'b0; weight_first_row <= {WAW{1'b0}};
        end else begin
            // One-cycle strobes
            start_r <= 1'b0; wready_clear_r <= 1'b0; load_seed_r <= 1'b0; flush_r <= 1'b0;
            desc_wr_en <= 1'b0; wready_set <= 1'b0; qparam_wr_en <= 1'b0; weight_restart <= 1'b0;

            if(wr_fire) begin
                s_axi_bvalid <= 1'b1;
                case(wr_word)
                    10'h000: begin
                        start_r <= wd[0] && !busy;
                        wready_clear_r <= wd[1];
                        load_seed_r <= wd[2];
                        flush_r <= wd[3] && !busy;
                    end
                    10'h002: irq_en <= wd[0];
                    10'h004: begin
                        cfg_N <= wd[0 +: LW];
                        cfg_B <= wd[8 +: LW];
                        cfg_S <= wd[16 +: SW];
                    end
                    10'h005: begin
                        umps_en <= wd[0];
                        utag_en <= wd[1];
                        early_exit_en <= wd[2];
                        umps_thresh <= wd[15:8];
                        utag_zero_thresh <= wd[23:16];
                        utag_high_count <= wd[31:24];
                    end
                    10'h006: begin
                        exit_thresh <= wd[15:0];
                        exit_min <= wd[16 +: SW];
                    end
                    10'h007: weight_mode <= wd[0];
                    10'h008: begin
                        weight_first_row <= wd[WAW-1:0];
                        weight_restart <= 1'b1;
                    end
                    10'h009: begin
                        wready_layer <= wd[LW-1:0];
                        wready_set <= 1'b1;
                    end
                    10'h010: seed[31:0] <= wd;
                    10'h011: seed[63:32] <= wd;
                    10'h012: seed[95:64] <= wd;
                    10'h013: seed[127:96] <= wd;
                    10'h014: desc[31:0] <= wd;
                    10'h015: desc[63:32] <= wd;
                    10'h016: desc[95:64] <= wd;
                    10'h017: desc[127:96] <= wd;
                    10'h018: desc[159:128] <= wd;
                    10'h019: begin
                        desc_wr_addr <= wd[LW-1:0];
                        desc_wr_en <= 1'b1;
                    end
                    10'h01C: qp_addr <= wd[BAW-1:0];
                    10'h01D: qp_scale <= wd[15:0];
                    10'h01E: begin
                        qp_bias <= wd;
                        qparam_wr_addr <= qp_addr;
                        qparam_wr_en <= 1'b1;
                        qp_addr <= qp_addr + 1'b1;
                    end
                    default: begin
                    end
                endcase
            end else if(s_axi_bready) begin
                s_axi_bvalid <= 1'b0;
            end

            // Finished: the results are final and the controller is idle
            finished_d <= finished;
            if(finished && !finished_d) begin
                irq_stat <= 1'b1;
            end else if(wr_fire && (wr_word == 10'h003) && wd[0]) begin
                irq_stat <= 1'b0;
            end
        end
    end

    assign irq = irq_en && irq_stat;

    //--------------------------------------------------------------------------
    // Input stream: weights or layer inputs
    //--------------------------------------------------------------------------
    wire dram_data_ready;
    assign s_axis_tready = weight_mode ? !weight_restart : dram_data_ready;
    wire weight_wr_en = s_axis_tvalid && weight_mode && !weight_restart;
    wire dram_data_valid = s_axis_tvalid && !weight_mode;

    reg [WBW-1:0] weight_bank;
    reg [WAW-1:0] weight_row;
    reg [31:0] weight_cnt, in_cnt, out_cnt, spill_cnt, cycle_cnt;
    wire out_valid, spill_valid, layer_done;

    always @(posedge aclk or negedge aresetn) begin
        if(!aresetn) begin
            weight_bank <= {WBW{1'b0}};
            weight_row <= {WAW{1'b0}};
            weight_cnt <= 32'd0;
            in_cnt <= 32'd0;
            out_cnt <= 32'd0;
            spill_cnt <= 32'd0;
            cycle_cnt <= 32'd0;
        end else begin
            if(weight_restart) begin
                weight_bank <= {WBW{1'b0}};
                weight_row <= weight_first_row;
                weight_cnt <= 32'd0;
            end else if(weight_wr_en) begin
                weight_cnt <= weight_cnt + 1'b1;
                if(weight_bank == PF-1) begin
                    weight_bank <= {WBW{1'b0}};
                    weight_row <= weight_row + 1'b1;
                end else begin
                    weight_bank <= weight_bank + 1'b1;
                end
            end
            if(start_r) begin
                in_cnt <= 32'd0;
                out_cnt <= 32'd0;
                spill_cnt <= 32'd0;
                cycle_cnt <= 32'd0;
            end else begin
                if(dram_data_valid && dram_data_ready) in_cnt <= in_cnt + 1'b1;
                if(out_valid) out_cnt <= out_cnt + 1'b1;
                if(spill_valid) spill_cnt <= spill_cnt + 1'b1;
                if(busy) cycle_cnt <= cycle_cnt + 1'b1;
            end
        end
    end

    //--------------------------------------------------------------------------
    // Accelerator
    //--------------------------------------------------------------------------
    wire sampler_ready, sc_overflow, early_exit_triggered, eval_pending;
    wire [(PF*8)-1:0] mean_prediction, out_data, spill_data;
    wire [(PF*VW)-1:0] uncertainty_score;
    wire [LW-1:0] current_layer, perf_layer;
    wire [SW-1:0] current_sample, samples_executed;
    wire perf_valid;
    wire [31:0] perf_ingress, perf_compute, perf_stall, perf_prefetch;
    wire [IC_ADDR_WIDTH+1:0] ic_lines, high_u_cached, low_u_bypassed;
    wire [IC_ADDR_WIDTH+$clog2(PF):0] ic_bytes;
    wire out_almost_full, spill_almost_full, out_overflow, spill_overflow;

    bcnn_top #(
        .PC(PC), .PF(PF), .PV(1),
        .RAM_DEPTH(RAM_DEPTH),
        .WEIGHT_DEPTH(WEIGHT_DEPTH),
        .BIAS_DEPTH(BIAS_DEPTH),
        .SC_DEPTH(SC_DEPTH),
        .MAX_POOL_W(MAX_POOL_W),
        .IC_RAM_DEPTH(IC_RAM_DEPTH),
        .IC_ADDR_WIDTH(IC_ADDR_WIDTH)
    ) u_core (
        .clk(aclk),
        .rst_n(aresetn),
        .start_inference(start_r),
        .busy(busy),
        .inference_done(),
        .total_layers_N(cfg_N),
        .bayesian_layers_B(cfg_B),
        .total_samples_S(cfg_S),
        .desc_wr_en(desc_wr_en),
        .desc_wr_addr(desc_wr_addr),
        .desc_wr_data(desc[`DESC_WIDTH-1:0]),
        .weight_wr_en(weight_wr_en),
        .weight_wr_bank(weight_bank),
        .weight_wr_addr(weight_row),
        .weight_wr_data(s_axis_tdata),
        .qparam_wr_en(qparam_wr_en),
        .qparam_wr_addr(qparam_wr_addr),
        .qparam_wr_scale(qp_scale),
        .qparam_wr_bias(qp_bias),
        .wready_set(wready_set),
        .wready_layer(wready_layer),
        .wready_clear(wready_clear_r),
        .dram_data_valid(dram_data_valid),
        .dram_data_ready(dram_data_ready),
        .dram_data_in(s_axis_tdata),
        .load_seed(load_seed_r),
        .seed_in(seed),
        .sampler_ready(sampler_ready),
        .umps_en(umps_en),
        .umps_thresh(umps_thresh),
        .utag_en(utag_en),
        .utag_zero_thresh(utag_zero_thresh),
        .utag_high_count_th(utag_high_count[HCW-1:0]),
        .early_exit_en(early_exit_en),
        .early_exit_thresh(exit_thresh),
        .early_exit_min_samples(exit_min),
        .mean_prediction(mean_prediction),
        .uncertainty_score(uncertainty_score),
        .reduction_done(reduction_done),
        .layer_features_out(out_data),
        .layer_features_valid(out_valid),
        .egress_stall(out_almost_full || spill_almost_full),
        .layer_done(layer_done),
        .current_layer(current_layer),
        .current_sample(current_sample),
        .sc_overflow(sc_overflow),
        .perf_valid(perf_valid),
        .perf_layer(perf_layer),
        .perf_ingress_cycles(perf_ingress),
        .perf_compute_cycles(perf_compute),
        .perf_stall_cycles(perf_stall),
        .perf_prefetch_cycles(perf_prefetch),
        .ic_lines_cached(ic_lines),
        .ic_bytes_used(ic_bytes),
        .ic_spill_data(spill_data),
        .ic_spill_valid(spill_valid),
        .high_u_cached_count(high_u_cached),
        .low_u_bypassed_count(low_u_bypassed),
        .current_line_u_tag(),
        .early_exit_triggered(early_exit_triggered),
        .samples_executed(samples_executed),
        .eval_pending(eval_pending)
    );

    //--------------------------------------------------------------------------
    // Output streams
    //--------------------------------------------------------------------------
    axis_packet_fifo #(
        .WIDTH(PF*8),
        .DEPTH(OUT_FIFO_DEPTH)
    ) u_out_fifo (
        .clk(aclk),
        .rst_n(aresetn),
        .clear(flush_r),
        .in_valid(out_valid),
        .in_data(out_data),
        .in_last(layer_done),
        .almost_full(out_almost_full),
        .overflow(out_overflow),
        .m_tvalid(m_axis_out_tvalid),
        .m_tdata(m_axis_out_tdata),
        .m_tlast(m_axis_out_tlast),
        .m_tready(m_axis_out_tready)
    );

    axis_packet_fifo #(
        .WIDTH(PF*8),
        .DEPTH(SPILL_FIFO_DEPTH)
    ) u_spill_fifo (
        .clk(aclk),
        .rst_n(aresetn),
        .clear(flush_r),
        .in_valid(spill_valid),
        .in_data(spill_data),
        .in_last(layer_done),
        .almost_full(spill_almost_full),
        .overflow(spill_overflow),
        .m_tvalid(m_axis_spill_tvalid),
        .m_tdata(m_axis_spill_tdata),
        .m_tlast(m_axis_spill_tlast),
        .m_tready(m_axis_spill_tready)
    );

    assign m_axis_out_tkeep = {PF{1'b1}};
    assign m_axis_spill_tkeep = {PF{1'b1}};

    //--------------------------------------------------------------------------
    // Per-layer cycle counters (last run of each layer)
    //--------------------------------------------------------------------------
    reg [127:0] perf_mem [0:(1<<LW)-1];
    integer p;
    initial begin
        for(p=0; p<(1<<LW); p=p+1) begin
            perf_mem[p] = 128'd0;
        end
    end
    always @(posedge aclk) begin
        if(perf_valid) begin
            perf_mem[perf_layer] <= {perf_prefetch, perf_stall, perf_compute, perf_ingress};
        end
    end
    wire [127:0] perf_rd = perf_mem[rd_word[2 +: LW]];

    //--------------------------------------------------------------------------
    // Register reads
    //--------------------------------------------------------------------------
    wire [511:0] mean_all = mean_prediction;       // zero-extended to 64 channels
    wire [1023:0] var_all = uncertainty_score;
    reg [31:0] rd_mux;

    always @(*) begin
        rd_mux = 32'd0;
        if(rd_word[9:8] == 2'b01) begin
            rd_mux = perf_rd[rd_word[1:0]*32 +: 32];                 // 0x400
        end else if(rd_word[9:4] == 6'h04) begin
            rd_mux = mean_all[rd_word[3:0]*32 +: 32];                // 0x100
        end else if(rd_word[9:5] == 5'h03) begin
            rd_mux = var_all[rd_word[4:0]*32 +: 32];                 // 0x180
        end else begin
            case(rd_word)
                10'h001: rd_mux = {21'd0, spill_overflow, out_overflow, sc_overflow, 3'd0,
                                   eval_pending, early_exit_triggered, sampler_ready, finished, busy};
                10'h002: rd_mux = irq_en;
                10'h003: rd_mux = irq_stat;
                10'h004: begin
                    rd_mux[0 +: LW] = cfg_N;
                    rd_mux[8 +: LW] = cfg_B;
                    rd_mux[16 +: SW] = cfg_S;
                end
                10'h005: rd_mux = {utag_high_count, utag_zero_thresh, umps_thresh, 5'd0, early_exit_en, utag_en, umps_en};
                10'h006: begin
                    rd_mux[15:0] = exit_thresh;
                    rd_mux[16 +: SW] = exit_min;
                end
                10'h007: rd_mux = weight_mode;
                10'h008: rd_mux = weight_row;
                10'h00A: rd_mux = weight_cnt;
                10'h00B: rd_mux = in_cnt;
                10'h00C: rd_mux = out_cnt;
                10'h00D: rd_mux = spill_cnt;
                10'h010: rd_mux = seed[31:0];
                10'h011: rd_mux = seed[63:32];
                10'h012: rd_mux = seed[95:64];
                10'h013: rd_mux = seed[127:96];
                10'h01C: rd_mux = qp_addr;
                10'h020: begin
                    rd_mux[0 +: LW] = current_layer;
                    rd_mux[8 +: SW] = current_sample;
                end
                10'h021: rd_mux = samples_executed;
                10'h022: rd_mux = ic_lines;
                10'h023: rd_mux = ic_bytes;
                10'h024: rd_mux = high_u_cached;
                10'h025: rd_mux = low_u_bypassed;
                10'h026: rd_mux = cycle_cnt;
                10'h03F: begin
                    rd_mux[7:0] = PC;
                    rd_mux[15:8] = PF;
                    rd_mux[31:16] = VERSION;
                end
                default: rd_mux = 32'd0;
            endcase
        end
    end

    always @(posedge aclk or negedge aresetn) begin
        if(!aresetn) begin
            s_axi_rvalid <= 1'b0;
            s_axi_rdata <= 32'd0;
        end else if(rd_fire) begin
            s_axi_rvalid <= 1'b1;
            s_axi_rdata <= rd_mux;
        end else if(s_axi_rready) begin
            s_axi_rvalid <= 1'b0;
        end
    end

endmodule
