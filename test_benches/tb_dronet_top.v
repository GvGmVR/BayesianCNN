`timescale 1ns / 1ps
//==============================================================================
// Testbench: tb_dronet_top.v
// System test of bcnn_top against scripts/dronet_golden.py.
//
// The golden model writes tb_cfg.vh and the hex files into a folder; compile
// with -I <that folder> so `include "tb_cfg.vh" finds them, for example:
//   python scripts/dronet_golden.py --preset mini --out sim/dronet_mini
//   iverilog -I rtl -I sim/dronet_mini -g2005-sv -o sim/dronet_mini/tb.out <rtl> test_benches/tb_dronet_top.v
//   vvp sim/dronet_mini/tb.out
//
// Host model:
//   1. reset, write every layer descriptor, the weight memory image and the
//      per-filter scale/bias entries (one beat per cycle);
//   2. load the LFSR seed;
//   3. start the inference and stream dram_in.hex whenever dram_data_ready is
//      high (the golden model lists every beat the host would read back from
//      DRAM, in order: image rows / strips and loop-backed layer outputs);
//   4. compare every layer_features_out beat with egress.hex (bit-exact) and
//      the final mean / variance with result.hex.
// Optional plusargs: +umps +utag +early_exit select the UAMH modes (the
// expected results do not change: UMPS and U-Tagging are lossless, early
// exit is checked against the statistics after samples_executed samples).
// +wstream: the host writes each layer's weights after start_inference,
// while earlier layers compute, and sets that layer's weights-ready flag.
// +perf: print the per-layer cycle counters (totals are always printed).
// +ee_eps=<n>: early-exit tolerance on the variance change (default 60).
// +expect_ee: fail unless early exit was taken; +expect_spill: fail unless
// U-Tagging spilled lines to the host and replayed them.
//==============================================================================
`include "bcnn_pkg.vh"
`include "tb_cfg.vh"

module tb_dronet_top;

    localparam PC = `TB_PC;
    localparam PF = `TB_PF;
    localparam DW = `DATA_WIDTH;
    localparam VW = 2*DW;
    localparam LW = `LAYER_CNT_WIDTH;
    localparam SW = `SAMPLE_CNT_WIDTH;
    localparam WAW = $clog2(`TB_WEIGHT_DEPTH);
    localparam BAW = $clog2(`TB_BIAS_DEPTH);
    localparam WBW = (PF > 1) ? $clog2(PF) : 1;
    localparam ICD = `TB_IC_DEPTH;
    localparam ICW = $clog2(ICD);
    localparam [SW-1:0] EE_MIN = 3;
    reg [`EARLY_EXIT_THRESH_WIDTH-1:0] ee_eps;     // +ee_eps=<n>, default 60
    integer ee_eps_arg;
    localparam [$clog2(PF+1)-1:0] UTAG_HIGH_TH = PF/4;

    reg clk, rst_n;
    always #2.27 clk = ~clk;

    // DUT controls
    reg start_inference;
    reg [LW-1:0] total_layers_N, bayesian_layers_B;
    reg [SW-1:0] total_samples_S;
    reg desc_wr_en;
    reg [LW-1:0] desc_wr_addr;
    reg [`DESC_WIDTH-1:0] desc_wr_data;
    reg weight_wr_en;
    reg [WBW-1:0] weight_wr_bank;
    reg [WAW-1:0] weight_wr_addr;
    reg [(PC*DW)-1:0] weight_wr_data;
    reg qparam_wr_en;
    reg [BAW-1:0] qparam_wr_addr;
    reg signed [`QUANT_SCALE_WIDTH-1:0] qparam_wr_scale;
    reg signed [`QUANT_BIAS_WIDTH-1:0] qparam_wr_bias;
    reg dram_data_valid;
    reg [(PC*DW)-1:0] dram_data_in;
    reg load_seed;
    reg [`LFSR_WIDTH-1:0] seed_in;
    reg umps_en, utag_en, early_exit_en;
    reg wready_set, wready_clear;
    reg [LW-1:0] wready_layer;
    wire perf_valid;
    wire [LW-1:0] perf_layer;
    wire [31:0] perf_ingress_cycles, perf_compute_cycles, perf_stall_cycles, perf_prefetch_cycles;

    wire busy, inference_done, dram_data_ready, sampler_ready, reduction_done;
    wire [(PF*DW)-1:0] mean_prediction, layer_features_out, ic_spill_data;
    wire [(PF*VW)-1:0] uncertainty_score;
    wire layer_features_valid, layer_done, ic_spill_valid;
    wire [LW-1:0] current_layer;
    wire [SW-1:0] current_sample, samples_executed;
    wire [ICW+1:0] ic_lines_cached, high_u_cached_count, low_u_bypassed_count;
    wire [ICW+$clog2(PF):0] ic_bytes_used;
    wire [`UTAG_WIDTH-1:0] current_line_u_tag;
    wire early_exit_triggered, eval_pending, sc_overflow;

    bcnn_top #(
        .PC(PC), .PF(PF), .PV(1),
        .RAM_DEPTH(`TB_RAM_DEPTH),
        .WEIGHT_DEPTH(`TB_WEIGHT_DEPTH),
        .BIAS_DEPTH(`TB_BIAS_DEPTH),
        .SC_DEPTH(`TB_SC_DEPTH), .MAX_POOL_W(`TB_MAX_POOL_W),
        .IC_RAM_DEPTH(ICD), .IC_ADDR_WIDTH(ICW)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .start_inference(start_inference), .busy(busy), .inference_done(inference_done),
        .total_layers_N(total_layers_N), .bayesian_layers_B(bayesian_layers_B), .total_samples_S(total_samples_S),
        .desc_wr_en(desc_wr_en), .desc_wr_addr(desc_wr_addr), .desc_wr_data(desc_wr_data),
        .weight_wr_en(weight_wr_en), .weight_wr_bank(weight_wr_bank), .weight_wr_addr(weight_wr_addr),
        .weight_wr_data(weight_wr_data),
        .qparam_wr_en(qparam_wr_en), .qparam_wr_addr(qparam_wr_addr), .qparam_wr_scale(qparam_wr_scale),
        .qparam_wr_bias(qparam_wr_bias),
        .wready_set(wready_set), .wready_layer(wready_layer), .wready_clear(wready_clear),
        .perf_valid(perf_valid), .perf_layer(perf_layer), .perf_ingress_cycles(perf_ingress_cycles),
        .perf_compute_cycles(perf_compute_cycles), .perf_stall_cycles(perf_stall_cycles),
        .perf_prefetch_cycles(perf_prefetch_cycles),
        .dram_data_valid(dram_data_valid), .dram_data_ready(dram_data_ready), .dram_data_in(dram_data_in),
        .load_seed(load_seed), .seed_in(seed_in), .sampler_ready(sampler_ready),
        .umps_en(umps_en), .umps_thresh(8'sd16),
        .utag_en(utag_en), .utag_zero_thresh(8'sd4), .utag_high_count_th(UTAG_HIGH_TH),
        .early_exit_en(early_exit_en), .early_exit_thresh(ee_eps), .early_exit_min_samples(EE_MIN),
        .mean_prediction(mean_prediction), .uncertainty_score(uncertainty_score), .reduction_done(reduction_done),
        .layer_features_out(layer_features_out), .layer_features_valid(layer_features_valid), .egress_stall(1'b0),
        .layer_done(layer_done), .current_layer(current_layer), .current_sample(current_sample),
        .sc_overflow(sc_overflow),
        .ic_lines_cached(ic_lines_cached), .ic_bytes_used(ic_bytes_used),
        .ic_spill_data(ic_spill_data), .ic_spill_valid(ic_spill_valid),
        .high_u_cached_count(high_u_cached_count), .low_u_bypassed_count(low_u_bypassed_count),
        .current_line_u_tag(current_line_u_tag),
        .early_exit_triggered(early_exit_triggered), .samples_executed(samples_executed),
        .eval_pending(eval_pending)
    );

    // Golden data
    reg [`DESC_WIDTH-1:0] desc_mem [0:`TB_N];
    reg [(PC*DW)-1:0] w_mem [0:(`TB_N_WWORDS*PF)-1];
    reg [47:0] qp_mem [0:`TB_N_QP-1];
    reg [(PC*DW)-1:0] in_mem [0:`TB_N_IN];
    reg [(PF*DW)-1:0] out_mem [0:`TB_N_OUT];
    reg [15:0] tag_mem [0:`TB_N_OUT];
    reg [(PF*VW)-1:0] res_mem [0:(2*`TB_S)-1];

    // U-Tagging spill store (host DRAM), returned in order on request
    reg [(PF*DW)-1:0] spill_mem [0:4095];
    integer spill_wr, spill_rd, spill_ret_total;

    integer error_count, in_ptr, out_ptr, i, k, f, cyc, layers_run;
    integer exp_s;
    integer wstream, w_during_compute, li, lj, wb, wrows, loaded;
    integer t_ing, t_comp, t_stall, t_pf;
    reg [(PF*DW)-1:0] exp_mean;
    reg [(PF*VW)-1:0] exp_var;

    //--------------------------------------------------------------------------
    // DRAM model: feed input beats; in a replay layer, return spilled lines
    //--------------------------------------------------------------------------
    always @(negedge clk) begin
        if(!rst_n) begin
            dram_data_valid <= 1'b0;
        end else if(dut.src_replay) begin
            dram_data_valid <= (spill_rd < spill_wr) && dram_data_ready;
            dram_data_in <= spill_mem[spill_rd];
        end else begin
            dram_data_valid <= busy && (in_ptr < `TB_N_IN);
            dram_data_in <= in_mem[in_ptr];
        end
    end

    always @(posedge clk) begin
        if(rst_n && dram_data_valid && dram_data_ready) begin
            if(dut.src_replay) begin
                spill_rd = spill_rd + 1;
                spill_ret_total = spill_ret_total + 1;
            end
            else in_ptr = in_ptr + 1;
        end
        if(rst_n && ic_spill_valid) begin
            spill_mem[spill_wr] = ic_spill_data;
            spill_wr = spill_wr + 1;
        end
    end

    // Replay of every sample re-reads the spilled lines from the start
    always @(posedge clk) begin
        if(rst_n && dut.replay_load_r) spill_rd = 0;
    end

    //--------------------------------------------------------------------------
    // Egress checker
    //--------------------------------------------------------------------------
    always @(posedge clk) begin
        if(rst_n && layer_features_valid) begin
            if(out_ptr >= `TB_N_OUT) begin
                if(error_count < 20) $display("[ERROR] Extra egress beat (sample %0d layer %0d)", current_sample, current_layer);
                error_count = error_count + 1;
            end else if(layer_features_out !== out_mem[out_ptr]) begin
                if(error_count < 20) begin
                    $display("[ERROR] Egress beat %0d (sample %0d layer %0d): mismatch", out_ptr,
                             tag_mem[out_ptr] >> 8, tag_mem[out_ptr] & 8'hFF);
                    for(f=0; f<PF; f=f+1) begin
                        if(layer_features_out[f*DW +: DW] !== out_mem[out_ptr][f*DW +: DW])
                            $display("        filter %0d: got %0d, expected %0d", f,
                                     $signed(layer_features_out[f*DW +: DW]), $signed(out_mem[out_ptr][f*DW +: DW]));
                    end
                end
                error_count = error_count + 1;
            end
            out_ptr = out_ptr + 1;
        end
        if(rst_n && layer_done) layers_run = layers_run + 1;
        if(rst_n && weight_wr_en && (dut.state == 3'd4)) w_during_compute = w_during_compute + 1;
        if(rst_n && perf_valid) begin
            t_ing = t_ing + perf_ingress_cycles;
            t_comp = t_comp + perf_compute_cycles;
            t_stall = t_stall + perf_stall_cycles;
            t_pf = t_pf + perf_prefetch_cycles;
            if($test$plusargs("perf"))
                $display("[PERF] sample %0d layer %0d: ingress %0d compute %0d stall %0d prefetch(hidden) %0d",
                         current_sample, perf_layer, perf_ingress_cycles, perf_compute_cycles,
                         perf_stall_cycles, perf_prefetch_cycles);
        end
    end

    // Weight rows of layer l: KH x KW x C_tiles x F_tiles rows of PF words from W_BASE
    function integer layer_wbase(input integer l);
        layer_wbase = desc_mem[l][`DESC_W_BASE +: `DESC_ADDR_W];
    endfunction
    function integer layer_wrows(input integer l);
        layer_wrows = desc_mem[l][`DESC_KH +: `DESC_K_W] * desc_mem[l][`DESC_KW +: `DESC_K_W] *
                      desc_mem[l][`DESC_C_TILES +: `DESC_TILE_W] * desc_mem[l][`DESC_F_TILES +: `DESC_TILE_W];
    endfunction

    // Write the weights of layer l unless an earlier layer (same W_BASE) already did,
    // then set the layer's weights-ready flag
    task load_layer_weights(input integer l);
        integer r, b, seen;
        begin
            seen = 0;
            for(lj=1; lj<l; lj=lj+1) if(layer_wbase(lj) == layer_wbase(l)) seen = 1;
            if(!seen) begin
                wb = layer_wbase(l);
                wrows = layer_wrows(l);
                for(r=0; r<wrows; r=r+1) begin
                    for(b=0; b<PF; b=b+1) begin
                        @(negedge clk);
                        weight_wr_en = 1; weight_wr_addr = wb + r; weight_wr_bank = b;
                        weight_wr_data = w_mem[(wb + r)*PF + b];
                    end
                end
                @(negedge clk); weight_wr_en = 0;
            end
            @(negedge clk); wready_set = 1; wready_layer = l;
            @(negedge clk); wready_set = 0;
        end
    endtask

    initial begin
        #(2000000000.0);
        $display("[ERROR] Timeout");
        $display("   TESTBENCH COMPLETED WITH %0d ERRORS.", error_count + 1);
        $finish;
    end

    initial begin
        if(!$test$plusargs("nodump")) begin
            $dumpfile("sim/dronet_top_simulation.vcd");
            $dumpvars(1, tb_dronet_top);
        end
        clk = 0; rst_n = 0;
        start_inference = 0; total_layers_N = `TB_N; bayesian_layers_B = `TB_B; total_samples_S = `TB_S;
        desc_wr_en = 0; desc_wr_addr = 0; desc_wr_data = 0;
        weight_wr_en = 0; weight_wr_bank = 0; weight_wr_addr = 0; weight_wr_data = 0;
        qparam_wr_en = 0; qparam_wr_addr = 0; qparam_wr_scale = 0; qparam_wr_bias = 0;
        dram_data_valid = 0; dram_data_in = 0; load_seed = 0; seed_in = `TB_SEED;
        wready_set = 0; wready_clear = 0; wready_layer = 0;
        wstream = $test$plusargs("wstream");
        w_during_compute = 0; t_ing = 0; t_comp = 0; t_stall = 0; t_pf = 0;
        umps_en = $test$plusargs("umps");
        utag_en = $test$plusargs("utag");
        early_exit_en = $test$plusargs("early_exit");
        if(!$value$plusargs("ee_eps=%d", ee_eps_arg)) ee_eps_arg = 60;
        ee_eps = ee_eps_arg;
        error_count = 0; in_ptr = 0; out_ptr = 0; layers_run = 0; spill_wr = 0; spill_rd = 0; spill_ret_total = 0;

        $readmemh(`TB_F_DESC, desc_mem);
        $readmemh(`TB_F_WEIGHTS, w_mem);
        $readmemh(`TB_F_QPARAMS, qp_mem);
        $readmemh(`TB_F_DRAM_IN, in_mem);
        $readmemh(`TB_F_EGRESS, out_mem);
        $readmemh(`TB_F_EGRESS_TAG, tag_mem);
        $readmemh(`TB_F_RESULT, res_mem);

        $display("===== DRONET SYSTEM TEST: %s =====", `TB_NAME);
        $display("  modes: umps=%0d utag=%0d early_exit=%0d wstream=%0d", umps_en, utag_en, early_exit_en, wstream);
        #20 rst_n = 1;

        // 1. Host loads descriptors, weights and per-filter parameters
        for(i=1; i<=`TB_N; i=i+1) begin
            @(negedge clk);
            desc_wr_en = 1; desc_wr_addr = i; desc_wr_data = desc_mem[i];
        end
        @(negedge clk); desc_wr_en = 0;
        @(negedge clk); wready_clear = 1;
        @(negedge clk); wready_clear = 0;
        if(!wstream) begin
            for(i=0; i<`TB_N_WWORDS*PF; i=i+1) begin
                @(negedge clk);
                weight_wr_en = 1; weight_wr_addr = i / PF; weight_wr_bank = i % PF; weight_wr_data = w_mem[i];
            end
            @(negedge clk); weight_wr_en = 0;
            for(i=1; i<=`TB_N; i=i+1) begin
                @(negedge clk); wready_set = 1; wready_layer = i;
            end
            @(negedge clk); wready_set = 0;
        end
        for(i=0; i<`TB_N_QP; i=i+1) begin
            @(negedge clk);
            qparam_wr_en = 1; qparam_wr_addr = i; {qparam_wr_scale, qparam_wr_bias} = qp_mem[i];
        end
        @(negedge clk); qparam_wr_en = 0;

        // 2. Seed load: masks come from this seed after the 128-cycle warm-up
        @(negedge clk); load_seed = 1;
        @(negedge clk); load_seed = 0;

        // 3. Run
        @(negedge clk); start_inference = 1;
        @(negedge clk); start_inference = 0;
        cyc = 0;
        fork
            begin
                // +wstream: weights of layer l are written while layers < l compute
                if(wstream) for(li=1; li<=`TB_N; li=li+1) load_layer_weights(li);
            end
            begin
                @(negedge clk);
                while(busy) begin
                    @(negedge clk);
                    cyc = cyc + 1;
                end
            end
        join
        // the reducer's divider finishes after the last layer
        k = 0;
        while(!reduction_done && k < 200) begin
            @(negedge clk);
            k = k + 1;
        end
        repeat(4) @(negedge clk);

        // 4. Checks
        $display("[INFO] %0d cycles, %0d layers executed, samples_executed=%0d, early_exit=%0d",
                 cyc, layers_run, samples_executed, early_exit_triggered);
        if(umps_en || utag_en)
            $display("[INFO] IC: %0d lines in %0d bytes, spilled %0d, high_u_cached %0d, low_u_bypassed %0d",
                     ic_lines_cached, ic_bytes_used, spill_wr, high_u_cached_count, low_u_bypassed_count);
        $display("[INFO] cycle totals: ingress %0d, compute %0d, stall %0d, hidden ingress (prefetch) %0d",
                 t_ing, t_comp, t_stall, t_pf);
        // Machine-readable telemetry for scripts/run_hardware_benchmarks.py
        $display("BM cycles %0d", cyc);
        $display("BM layers_run %0d", layers_run);
        $display("BM samples %0d", samples_executed);
        $display("BM early_exit %0d", early_exit_triggered);
        $display("BM dram_in_beats %0d", in_ptr);
        $display("BM egress_beats %0d", out_ptr);
        $display("BM spill_beats %0d", spill_wr);
        $display("BM spill_return_beats %0d", spill_ret_total);
        $display("BM weight_words %0d", `TB_N_WWORDS * PF);
        $display("BM ic_lines %0d", ic_lines_cached);
        $display("BM ic_bytes %0d", ic_bytes_used);
        $display("BM ingress_cycles %0d", t_ing);
        $display("BM compute_cycles %0d", t_comp);
        $display("BM stall_cycles %0d", t_stall);
        $display("BM hidden_ingress_cycles %0d", t_pf);
        if(wstream) begin
            $display("[INFO] %0d weight words written while a layer was computing", w_during_compute);
            if(w_during_compute == 0) begin
                $display("[ERROR] +wstream: no weight write overlapped a computing layer");
                error_count = error_count + 1;
            end
        end
        if($test$plusargs("expect_ee") && !early_exit_triggered) begin
            $display("[ERROR] +expect_ee: early exit was not taken");
            error_count = error_count + 1;
        end
        if($test$plusargs("expect_spill") && spill_wr == 0) begin
            $display("[ERROR] +expect_spill: no IC line was spilled");
            error_count = error_count + 1;
        end
        if(in_ptr != `TB_N_IN) begin
            $display("[ERROR] DRAM input beats consumed %0d, expected %0d", in_ptr, `TB_N_IN);
            error_count = error_count + 1;
        end
        exp_s = early_exit_en ? samples_executed : `TB_S;
        if(!early_exit_en && out_ptr != `TB_N_OUT) begin
            $display("[ERROR] Egress beats %0d, expected %0d", out_ptr, `TB_N_OUT);
            error_count = error_count + 1;
        end else if(error_count == 0) begin
            $display("[TEST 1 PASSED] %0d egress beats of every executed layer bit-exact.", out_ptr);
        end
        if(sc_overflow) begin
            $display("[ERROR] Shortcut buffer overflow (SC_DEPTH %0d)", `TB_SC_DEPTH);
            error_count = error_count + 1;
        end
        if(!reduction_done) begin
            $display("[ERROR] reduction_done not set");
            error_count = error_count + 1;
        end
        if(exp_s < 1 || exp_s > `TB_S) begin
            $display("[ERROR] samples_executed=%0d out of range", exp_s);
            error_count = error_count + 1;
            exp_s = `TB_S;
        end
        exp_mean = res_mem[2*(exp_s-1)];
        exp_var = res_mem[2*(exp_s-1)+1];
        k = 0;
        for(f=0; f<PF; f=f+1) begin
            if(mean_prediction[f*DW +: DW] !== exp_mean[f*DW +: DW] || uncertainty_score[f*VW +: VW] !== exp_var[f*VW +: VW]) begin
                $display("[ERROR] Output %0d: mean %0d var %0d, expected mean %0d var %0d", f,
                         $signed(mean_prediction[f*DW +: DW]), uncertainty_score[f*VW +: VW],
                         $signed(exp_mean[f*DW +: DW]), exp_var[f*VW +: VW]);
                error_count = error_count + 1;
                k = k + 1;
            end
        end
        if(k == 0)
            $display("[TEST 2 PASSED] Mean / variance after %0d samples bit-exact (steering %0d var %0d, collision %0d var %0d).",
                     exp_s, $signed(mean_prediction[0 +: DW]), uncertainty_score[0 +: VW],
                     $signed(mean_prediction[DW +: DW]), uncertainty_score[VW +: VW]);
        if(error_count == 0) begin
            $display("   ALL DRONET SYSTEM TEST CASES PASSED PERFECTLY! (0 ERRORS)");
        end else begin
            $display("   TESTBENCH COMPLETED WITH %0d ERRORS.", error_count);
        end
        $finish;
    end

endmodule
