//==============================================================================
// Module: tb_benchmark.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: Benchmark - ResNet-18 tile workload on bcnn_top (driven by scripts/)
//------------------------------------------------------------------------------
// Purpose:
//   Runs one Bayesian inference of the ResNet-18 tile workload exported by
//   scripts/export_resnet_hex.py and prints machine-readable telemetry for
//   scripts/run_hardware_benchmarks.py (Case 3: baseline, Case 4: full UAMH).
//
// Architectural Inputs:
//   - data/real_input_frame.hex   : 16 pixels x 64 INT8 channels (one line per pixel).
//   - data/real_layer_weights.hex : 4 layers x 64 filters x 64 INT8 weights.
//   - data/benchmark_config.vh    : N, B, S, per-layer geometry / ReLU / pool / shift.
//   - Parameters IC_DEPTH / IC_AW : Intermediate-layer Cache size (iverilog -P).
//   - Plusargs +umps +utag +ee +eps=<n> +smin=<n> : UAMH configuration;
//     +nodump skips the waveform dump.
//
// Architectural Outputs:
//   - "BM <key> <value>" lines: cycles, off-chip traffic, IC telemetry, samples.
//   - "BM_FINAL <s> <64 values>" per Monte Carlo sample, "BM_MEAN" / "BM_VAR".
//
// Description:
//   The testbench models the host and an ideal DRAM (one 512-bit beat per cycle,
//   no latency): it streams each layer's input (the previous layer's egress),
//   pushes one 4 KiB weight word per layer execution, stores spilled IC lines and
//   returns them in order during replay layers, and pushes the next layer's
//   weights only after eval_pending clears. Off-chip traffic is counted in
//   512-bit beats; a weight word counts as PC x PF x 8 / 512 = 64 beats.
//   Cycles are counted from start_inference to reduction_done.
//==============================================================================

`timescale 1ns / 1ps
`include "bcnn_pkg.vh"
`include "benchmark_config.vh"

module tb_benchmark;

    parameter IC_DEPTH = 16;
    parameter IC_AW = 4;

    localparam DW = `DATA_WIDTH;
    localparam NCH = `PF * `PV;
    localparam VW = 2 * `DATA_WIDTH;
    localparam LINE_W = NCH * DW;
    localparam WORD_BEATS = (`PC * `PF * DW) / LINE_W;

    localparam signed [`UMPS_THRESH_WIDTH-1:0] UMPS_TAU = `UMPS_DEFAULT_THRESH;
    localparam signed [DW-1:0] UTAG_ZT = `UTAG_ZERO_THRESH;
    localparam [$clog2(NCH+1)-1:0] UTAG_HC = `UTAG_HIGH_COUNT_TH;

    reg clk, rst_n, start_inference;
    reg [`LAYER_CNT_WIDTH-1:0] total_layers_N, bayesian_layers_B;
    reg [`SAMPLE_CNT_WIDTH-1:0] total_samples_S;
    reg [`DIM_WIDTH-1:0] H, W, L_frames;
    reg [`TILE_CNT_WIDTH-1:0] C_tiles, W_tiles;
    reg [`KERNEL_DIM_WIDTH-1:0] KH, KW, KL;
    reg [`STRIDE_WIDTH-1:0] stride;
    reg mode_3d, relu_en, sc_en;
    reg [`POOL_MODE_WIDTH-1:0] pool_mode;
    reg signed [`QUANT_SCALE_WIDTH-1:0] quant_scale;
    reg [`QUANT_SHIFT_WIDTH-1:0] quant_shift;
    reg signed [`QUANT_BIAS_WIDTH-1:0] quant_bias;
    reg dram_data_valid;
    reg [(`PC*DW)-1:0] dram_data_in;
    reg weight_push;
    reg [(`PC*`PF*DW)-1:0] weight_din;
    reg [LINE_W-1:0] sc_features_in;
    reg load_seed;
    reg [`LFSR_WIDTH-1:0] seed_in;
    reg umps_en, utag_en, early_exit_en;
    reg [`EARLY_EXIT_THRESH_WIDTH-1:0] ee_thresh;
    reg [`SAMPLE_CNT_WIDTH-1:0] ee_min;

    wire busy, inference_done, dram_data_ready, weight_full;
    wire [LINE_W-1:0] mean_prediction;
    wire [(NCH*VW)-1:0] uncertainty_score;
    wire reduction_done;
    wire [LINE_W-1:0] layer_features_out;
    wire layer_features_valid, layer_done;
    wire [IC_AW+1:0] ic_lines_cached;
    wire [IC_AW+$clog2(NCH):0] ic_bytes_used;
    wire [LINE_W-1:0] ic_spill_data;
    wire ic_spill_valid;
    wire [IC_AW+1:0] high_u_cached_count, low_u_bypassed_count;
    wire [`UTAG_WIDTH-1:0] current_line_u_tag;
    wire early_exit_triggered;
    wire [`SAMPLE_CNT_WIDTH-1:0] samples_executed;
    wire eval_pending;

    bcnn_top #(
        .IC_RAM_DEPTH(IC_DEPTH),
        .IC_ADDR_WIDTH(IC_AW)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .start_inference(start_inference),
        .busy(busy),
        .inference_done(inference_done),
        .total_layers_N(total_layers_N),
        .bayesian_layers_B(bayesian_layers_B),
        .total_samples_S(total_samples_S),
        .H(H),
        .W(W),
        .C_tiles(C_tiles),
        .W_tiles(W_tiles),
        .L_frames(L_frames),
        .KH(KH),
        .KW(KW),
        .KL(KL),
        .stride(stride),
        .mode_3d(mode_3d),
        .relu_en(relu_en),
        .sc_en(sc_en),
        .pool_mode(pool_mode),
        .quant_scale(quant_scale),
        .quant_shift(quant_shift),
        .quant_bias(quant_bias),
        .dram_data_valid(dram_data_valid),
        .dram_data_ready(dram_data_ready),
        .dram_data_in(dram_data_in),
        .weight_push(weight_push),
        .weight_din(weight_din),
        .weight_full(weight_full),
        .sc_features_in(sc_features_in),
        .load_seed(load_seed),
        .seed_in(seed_in),
        .umps_en(umps_en),
        .umps_thresh(UMPS_TAU),
        .utag_en(utag_en),
        .utag_zero_thresh(UTAG_ZT),
        .utag_high_count_th(UTAG_HC),
        .early_exit_en(early_exit_en),
        .early_exit_thresh(ee_thresh),
        .early_exit_min_samples(ee_min),
        .mean_prediction(mean_prediction),
        .uncertainty_score(uncertainty_score),
        .reduction_done(reduction_done),
        .layer_features_out(layer_features_out),
        .layer_features_valid(layer_features_valid),
        .layer_done(layer_done),
        .ic_lines_cached(ic_lines_cached),
        .ic_bytes_used(ic_bytes_used),
        .ic_spill_data(ic_spill_data),
        .ic_spill_valid(ic_spill_valid),
        .high_u_cached_count(high_u_cached_count),
        .low_u_bypassed_count(low_u_bypassed_count),
        .current_line_u_tag(current_line_u_tag),
        .early_exit_triggered(early_exit_triggered),
        .samples_executed(samples_executed),
        .eval_pending(eval_pending)
    );

    always #2.27 clk = ~clk;

    // Workload (from data/)
    reg [LINE_W-1:0] in_mem [0:`BM_NPIX-1];
    reg [LINE_W-1:0] w_mem [0:`BM_NLINES_W-1];
    integer cfg_h [1:`BM_N];
    integer cfg_w [1:`BM_N];
    integer cfg_relu [1:`BM_N];
    integer cfg_pool [1:`BM_N];
    integer cfg_shift [1:`BM_N];

    // Host DRAM model
    reg [LINE_W-1:0] cur_in [0:`BM_NPIX-1];
    reg [LINE_W-1:0] egress [0:`BM_NPIX-1];
    reg [LINE_W-1:0] spill_mem [0:`BM_NPIX-1];
    integer feed_idx, feed_len, eg_cnt, spill_wr, spill_rd;
    reg drv_spill;

    // Telemetry
    integer cycles, counting, dram_in_beats, weight_words, egress_beats, spill_write_beats, spill_read_beats;
    integer layers_run, k, f, si, li, l_next, more, wait_cnt, ival;

    task set_layer_config(input integer ln);
        begin
            H = cfg_h[ln];
            W = cfg_w[ln];
            W_tiles = cfg_w[ln] / `PV;
            relu_en = cfg_relu[ln];
            pool_mode = cfg_pool[ln] ? `POOL_MODE_AVG : `POOL_MODE_BYPASS;
            quant_scale = 1;
            quant_shift = cfg_shift[ln];
            quant_bias = 0;
        end
    endtask

    task push_weights(input integer ln);
        integer fi;
        begin
            for(fi=0; fi<`PF; fi=fi+1) weight_din[fi*LINE_W +: LINE_W] = w_mem[(ln-1)*`PF+fi];
            weight_push = 1'b1;
            weight_words = weight_words + 1;
            @(negedge clk);
            weight_push = 1'b0;
        end
    endtask

    // Ideal DRAM: input beats, or stored spilled lines during the replay layer
    always @(negedge clk) begin
        if(dram_data_valid) begin
            if(drv_spill) begin
                spill_rd = spill_rd + 1;
                spill_read_beats = spill_read_beats + 1;
            end else begin
                feed_idx = feed_idx + 1;
                dram_in_beats = dram_in_beats + 1;
            end
        end
        if(dram_data_ready && dut.src_replay && spill_rd < spill_wr) begin
            dram_data_in = spill_mem[spill_rd];
            drv_spill = 1'b1;
            dram_data_valid = 1'b1;
        end else if(dram_data_ready && !dut.src_replay && feed_idx < feed_len) begin
            dram_data_in = cur_in[feed_idx];
            drv_spill = 1'b0;
            dram_data_valid = 1'b1;
        end else begin
            dram_data_valid = 1'b0;
        end
    end

    always @(posedge clk) begin
        if(counting) cycles = cycles + 1;
        if(layer_features_valid) begin
            egress[eg_cnt] = layer_features_out;
            eg_cnt = eg_cnt + 1;
            egress_beats = egress_beats + 1;
        end
        if(ic_spill_valid) begin
            spill_mem[spill_wr] = ic_spill_data;
            spill_wr = spill_wr + 1;
            spill_write_beats = spill_write_beats + 1;
        end
    end

    initial begin
        #20000000;
        $display("BM error timeout");
        $finish;
    end

    initial begin
        if(!$test$plusargs("nodump")) begin
            $dumpfile("sim/benchmark_simulation.vcd");
            $dumpvars(0, tb_benchmark);
        end
        $readmemh("data/real_input_frame.hex", in_mem);
        $readmemh("data/real_layer_weights.hex", w_mem);
        cfg_h[1] = `BM_H1; cfg_w[1] = `BM_W1; cfg_relu[1] = `BM_RELU1; cfg_pool[1] = `BM_POOL1; cfg_shift[1] = `BM_SHIFT1;
        cfg_h[2] = `BM_H2; cfg_w[2] = `BM_W2; cfg_relu[2] = `BM_RELU2; cfg_pool[2] = `BM_POOL2; cfg_shift[2] = `BM_SHIFT2;
        cfg_h[3] = `BM_H3; cfg_w[3] = `BM_W3; cfg_relu[3] = `BM_RELU3; cfg_pool[3] = `BM_POOL3; cfg_shift[3] = `BM_SHIFT3;
        cfg_h[4] = `BM_H4; cfg_w[4] = `BM_W4; cfg_relu[4] = `BM_RELU4; cfg_pool[4] = `BM_POOL4; cfg_shift[4] = `BM_SHIFT4;

        umps_en = $test$plusargs("umps");
        utag_en = $test$plusargs("utag");
        early_exit_en = $test$plusargs("ee");
        ee_thresh = `DEFAULT_EXIT_THRESH;
        ee_min = `MIN_SAMPLES_EXIT;
        if($value$plusargs("eps=%d", ival)) ee_thresh = ival;
        if($value$plusargs("smin=%d", ival)) ee_min = ival;

        clk = 0; rst_n = 0; start_inference = 0;
        L_frames = 1; C_tiles = 1; KH = 1; KW = 1; KL = 1; stride = 1; mode_3d = 0; sc_en = 0;
        dram_data_valid = 0; dram_data_in = 0; weight_push = 0; weight_din = 0; sc_features_in = 0;
        load_seed = 0; seed_in = 0; drv_spill = 0;
        feed_idx = 0; eg_cnt = 0; spill_wr = 0; spill_rd = 0;
        cycles = 0; counting = 0; dram_in_beats = 0; weight_words = 0; egress_beats = 0;
        spill_write_beats = 0; spill_read_beats = 0; layers_run = 0;

        $display("BM config umps=%0d utag=%0d ee=%0d eps=%0d smin=%0d ic_depth=%0d N=%0d B=%0d S=%0d",
                 umps_en, utag_en, early_exit_en, ee_thresh, ee_min, IC_DEPTH, `BM_N, `BM_B, `BM_S);

        repeat(3) @(negedge clk);
        rst_n = 1;
        @(negedge clk);

        total_layers_N = `BM_N;
        bayesian_layers_B = `BM_B;
        total_samples_S = `BM_S;
        for(k=0; k<`BM_NPIX; k=k+1) cur_in[k] = in_mem[k];
        feed_len = `BM_NPIX;
        set_layer_config(1);
        push_weights(1);
        start_inference = 1'b1;
        counting = 1;
        @(negedge clk);
        start_inference = 1'b0;

        more = 1;
        while(more) begin
            while(!layer_done) @(negedge clk);
            si = dut.s5_sample_idx;
            li = dut.s5_layer_idx;
            layers_run = layers_run + 1;
            if(li == `BM_N) begin
                $write("BM_FINAL %0d", si);
                for(f=0; f<NCH; f=f+1) $write(" %0d", $signed(egress[0][f*DW +: DW]));
                $write("\n");
            end
            l_next = (li < `BM_N) ? li + 1 : `BM_N - `BM_B + 1;
            for(k=0; k<eg_cnt; k=k+1) cur_in[k] = egress[k];
            feed_len = eg_cnt;
            feed_idx = 0;
            eg_cnt = 0;
            spill_rd = 0;
            set_layer_config(l_next);
            @(negedge clk);
            while(eval_pending) @(negedge clk);
            repeat(2) @(negedge clk);
            if(busy) push_weights(l_next);
            else more = 0;
        end

        wait_cnt = 0;
        while(!reduction_done && wait_cnt < 1000) begin
            @(negedge clk);
            wait_cnt = wait_cnt + 1;
        end
        counting = 0;

        $write("BM_MEAN");
        for(f=0; f<NCH; f=f+1) $write(" %0d", $signed(mean_prediction[f*DW +: DW]));
        $write("\nBM_VAR");
        for(f=0; f<NCH; f=f+1) $write(" %0d", uncertainty_score[f*VW +: VW]);
        $write("\n");
        $display("BM cycles %0d", cycles);
        $display("BM reduction_done %0d", reduction_done);
        $display("BM layers_run %0d", layers_run);
        $display("BM samples_executed %0d", samples_executed);
        $display("BM early_exit_triggered %0d", early_exit_triggered);
        $display("BM dram_in_beats %0d", dram_in_beats);
        $display("BM weight_words %0d", weight_words);
        $display("BM weight_beats %0d", weight_words * WORD_BEATS);
        $display("BM egress_beats %0d", egress_beats);
        $display("BM spill_write_beats %0d", spill_write_beats);
        $display("BM spill_read_beats %0d", spill_read_beats);
        $display("BM ic_lines %0d", ic_lines_cached);
        $display("BM ic_bytes %0d", ic_bytes_used);
        $display("BM ic_capacity_bytes %0d", IC_DEPTH * NCH);
        $display("BM high_u_cached %0d", high_u_cached_count);
        $display("BM low_u_bypassed %0d", low_u_bypassed_count);
        $display("BM done");
        $finish;
    end

endmodule
