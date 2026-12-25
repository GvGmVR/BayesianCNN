`timescale 1ns / 1ps
//==============================================================================
// Testbench: tb_axi_top.v
// System test of bcnn_axi_top through its AXI ports only, against the same
// golden data as tb_dronet_top (scripts/dronet_golden.py, tb_cfg.vh).
//
// Host model (what the ARM software and the DMAs will do):
//   1. AXI4-Lite: descriptors, scale / bias entries, seed, network settings;
//   2. input stream in weight mode: the whole weight image, then WREADY flags;
//   3. input stream in data mode: every layer input, with random tvalid gaps;
//   4. output stream: random tready, plus long pauses that fill the output
//      buffer, so that the accelerator has to stop in the middle of a layer;
//   5. AXI4-Lite: wait for the interrupt, then read STATUS, mean and variance.
// Checks: every output beat, tlast exactly at the end of each layer, stable
// tdata while tready is low, beat counters, results, cycle counters, and that
// the core really paused. Runs the inference twice, so the restart is covered.
// Plusargs: +utag (needs B = 1: spilled lines go out on the spill stream and
// come back on the input stream for samples 2..S), +umps, +early_exit,
// +ee_eps=<n>, +expect_spill, +expect_ee.
//==============================================================================
`include "bcnn_pkg.vh"
`include "tb_cfg.vh"

module tb_axi_top;

    localparam PC = `TB_PC;
    localparam PF = `TB_PF;
    localparam FIFO = 64;

    reg aclk, aresetn;
    always #5 aclk = ~aclk;

    reg [11:0] awaddr, araddr;
    reg awvalid, wvalid, bready, arvalid, rready;
    reg [31:0] wdata;
    wire awready, wready, bvalid, arready, rvalid, irq;
    wire [31:0] rdata;
    wire [1:0] bresp, rresp;

    reg [(PC*8)-1:0] s_tdata;
    reg s_tvalid;
    wire s_tready;
    wire [(PF*8)-1:0] o_tdata, sp_tdata;
    wire [PF-1:0] o_tkeep, sp_tkeep;
    wire o_tvalid, o_tlast, sp_tvalid, sp_tlast;
    reg o_tready, sp_tready;

    bcnn_axi_top #(
        .PC(PC), .PF(PF),
        .RAM_DEPTH(`TB_RAM_DEPTH), .WEIGHT_DEPTH(`TB_WEIGHT_DEPTH), .BIAS_DEPTH(`TB_BIAS_DEPTH),
        .SC_DEPTH(`TB_SC_DEPTH), .MAX_POOL_W(`TB_MAX_POOL_W),
        .IC_RAM_DEPTH(`TB_IC_DEPTH), .IC_ADDR_WIDTH($clog2(`TB_IC_DEPTH)),
        .OUT_FIFO_DEPTH(FIFO), .SPILL_FIFO_DEPTH(FIFO)
    ) dut (
        .aclk(aclk), .aresetn(aresetn),
        .s_axi_awaddr(awaddr), .s_axi_awprot(3'd0), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(4'hF), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arprot(3'd0), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tlast(1'b0), .s_axis_tready(s_tready),
        .m_axis_out_tdata(o_tdata), .m_axis_out_tkeep(o_tkeep), .m_axis_out_tvalid(o_tvalid),
        .m_axis_out_tlast(o_tlast), .m_axis_out_tready(o_tready),
        .m_axis_spill_tdata(sp_tdata), .m_axis_spill_tkeep(sp_tkeep), .m_axis_spill_tvalid(sp_tvalid),
        .m_axis_spill_tlast(sp_tlast), .m_axis_spill_tready(sp_tready),
        .irq(irq)
    );

    // Golden data
    reg [`DESC_WIDTH-1:0] desc_mem [0:`TB_N];
    reg [(PC*8)-1:0] w_mem [0:(`TB_N_WWORDS*PF)-1];
    reg [47:0] qp_mem [0:`TB_N_QP-1];
    reg [(PC*8)-1:0] in_mem [0:`TB_N_IN];
    reg [(PF*8)-1:0] out_mem [0:`TB_N_OUT];
    reg [15:0] tag_mem [0:`TB_N_OUT];
    reg [(PF*16)-1:0] res_mem [0:(2*`TB_S)-1];
    reg [(PF*8)-1:0] spill_mem [0:4095];

    integer error_count, out_ptr, in_sent, spill_wr, spill_done, stall_cycles, pauses, seed, seed_sp;
    integer i, k, f, run, exp_s, ee_arg, timeout;
    reg umps, utag, ee, abort_feed, exp_last;
    reg [31:0] r, expw;
    reg [1023:0] exp_var;
    reg [511:0] exp_mean;

    task err(input [511:0] what, input integer got, input integer expected);
        begin
            error_count = error_count + 1;
            if(error_count < 20) $display("[ERROR] %0s: got %0d, expected %0d", what, got, expected);
        end
    endtask

    //--------------------------------------------------------------------------
    // AXI4-Lite master. Address and data arrive in random order.
    //--------------------------------------------------------------------------
    task axi_write(input [11:0] a, input [31:0] d);
        integer skew;
        begin
            skew = $urandom % 3;
            @(negedge aclk);
            awaddr = a; wdata = d;
            awvalid = (skew != 1); wvalid = (skew != 2);
            if(skew != 0) @(negedge aclk);
            awvalid = 1; wvalid = 1;
            #1;
            while(!(awready && wready)) begin @(negedge aclk); #1; end
            @(negedge aclk);
            awvalid = 0; wvalid = 0;
            repeat($urandom % 2) @(negedge aclk);
            bready = 1;
            while(!bvalid) @(negedge aclk);
            @(negedge aclk);
            bready = 0;
        end
    endtask

    task axi_read(input [11:0] a, output [31:0] d);
        begin
            @(negedge aclk);
            araddr = a; arvalid = 1;
            #1;
            while(!arready) begin @(negedge aclk); #1; end
            @(negedge aclk);
            arvalid = 0;
            while(!rvalid) @(negedge aclk);
            d = rdata;
            rready = 1;
            @(negedge aclk);
            rready = 0;
        end
    endtask

    // One beat on the input stream; returns early if the run was aborted
    task send_beat(input [(PC*8)-1:0] d, input integer gap_in);
        reg taken;
        begin
            if(gap_in > 0 && ($urandom % gap_in) == 0) begin
                s_tvalid = 0;
                repeat(1 + $urandom % 4) @(negedge aclk);
            end
            s_tdata = d; s_tvalid = 1; taken = 0;
            while(!taken && !abort_feed) begin
                @(posedge aclk);
                taken = s_tready;
                @(negedge aclk);
            end
            s_tvalid = 0;
        end
    endtask

    //--------------------------------------------------------------------------
    // Output stream receiver
    //--------------------------------------------------------------------------
    integer pause;
    always @(negedge aclk) begin
        if(!aresetn) begin
            o_tready <= 1'b0; sp_tready <= 1'b0; pause = 0;
        end else begin
            if(pause > 0) pause = pause - 1;
            else if(({$random(seed)} % 400) == 0) pause = 3000;
            o_tready <= (pause == 0) && (({$random(seed)} % 3) != 0);
            sp_tready <= ({$random(seed_sp)} % 3) != 0;
        end
    end

    reg hold_v, hold_l;
    reg [(PF*8)-1:0] hold_d;
    always @(posedge aclk) begin
        if(!aresetn) hold_v <= 1'b0;
        else begin
            if(hold_v && (!o_tvalid || o_tdata !== hold_d || o_tlast !== hold_l)) err("output changed while tready was low", out_ptr, 0);
            hold_v <= o_tvalid && !o_tready; hold_d <= o_tdata; hold_l <= o_tlast;
            if(o_tvalid && o_tready) begin
                if(out_ptr >= `TB_N_OUT) err("extra output beat", out_ptr, `TB_N_OUT);
                else begin
                    if(o_tdata !== out_mem[out_ptr]) err("output beat differs, index", out_ptr, out_ptr);
                    exp_last = (out_ptr == `TB_N_OUT-1) || (tag_mem[out_ptr+1] !== tag_mem[out_ptr]);
                    if(o_tlast !== exp_last) err("tlast wrong at output beat", out_ptr, exp_last);
                end
                out_ptr = out_ptr + 1;
            end
            if(sp_tvalid && sp_tready) begin
                spill_mem[spill_wr] = sp_tdata;
                spill_wr = spill_wr + 1;
                if(sp_tlast) spill_done = 1;
            end
            if(dut.u_core.egress_stall && dut.u_core.state == 3'd4) stall_cycles = stall_cycles + 1;
        end
    end

    initial begin
        #(400000000.0);
        $display("[ERROR] Timeout: %0d output beats, %0d input beats sent", out_ptr, in_sent);
        $finish;
    end

    initial begin
        aclk = 0; aresetn = 0; awvalid = 0; wvalid = 0; bready = 0; arvalid = 0; rready = 0;
        awaddr = 0; araddr = 0; wdata = 0; s_tvalid = 0; s_tdata = 0;
        error_count = 0; seed = 5; seed_sp = 6; abort_feed = 0; stall_cycles = 0;
        out_ptr = 0; in_sent = 0; spill_wr = 0; spill_done = 0;
        umps = $test$plusargs("umps"); utag = $test$plusargs("utag"); ee = $test$plusargs("early_exit");
        if(!$value$plusargs("ee_eps=%d", ee_arg)) ee_arg = 60;
        $readmemh(`TB_F_DESC, desc_mem);
        $readmemh(`TB_F_WEIGHTS, w_mem);
        $readmemh(`TB_F_QPARAMS, qp_mem);
        $readmemh(`TB_F_DRAM_IN, in_mem);
        $readmemh(`TB_F_EGRESS, out_mem);
        $readmemh(`TB_F_EGRESS_TAG, tag_mem);
        $readmemh(`TB_F_RESULT, res_mem);
        $display("===== AXI SYSTEM TEST: %s (umps=%0d utag=%0d early_exit=%0d) =====", `TB_NAME, umps, utag, ee);
        repeat(5) @(negedge aclk);
        aresetn = 1;

        axi_read(12'h0FC, r);
        if(r[7:0] != PC || r[15:8] != PF) err("ID register", r[15:0], (PF << 8) | PC);

        // 1. Descriptors, scales / biases, settings
        for(i=1; i<=`TB_N; i=i+1) begin
            for(k=0; k<5; k=k+1) axi_write(12'h050 + 4*k, desc_mem[i][k*32 +: 32]);
            axi_write(12'h064, i);
        end
        axi_write(12'h070, 0);
        for(i=0; i<`TB_N_QP; i=i+1) begin
            axi_write(12'h074, {16'd0, qp_mem[i][47:32]});
            axi_write(12'h078, qp_mem[i][31:0]);
        end
        axi_read(12'h070, r);
        if(r != (`TB_N_QP % `TB_BIAS_DEPTH)) err("QP_ADDR after writing", r, `TB_N_QP);
        axi_write(12'h010, (`TB_S << 16) | (`TB_B << 8) | `TB_N);
        axi_write(12'h014, ((PF/4) << 24) | (4 << 16) | (16 << 8) | (ee << 2) | (utag << 1) | umps);
        axi_write(12'h018, (3 << 16) | ee_arg);
        axi_write(12'h008, 1);

        // 2. Weights
        axi_write(12'h01C, 1);
        axi_write(12'h020, 0);
        axi_write(12'h000, 32'h2);
        @(negedge aclk);
        for(i=0; i<`TB_N_WWORDS*PF; i=i+1) send_beat(w_mem[i], 16);
        axi_read(12'h028, r);
        if(r != `TB_N_WWORDS*PF) err("WEIGHT_CNT", r, `TB_N_WWORDS*PF);
        axi_write(12'h01C, 0);
        for(i=1; i<=`TB_N; i=i+1) axi_write(12'h024, i);

        for(run=0; run<2; run=run+1) begin
            // 3. Same seed every run, so the same masks and results are expected
            for(k=0; k<4; k=k+1) begin
                expw = (128'd0 | `TB_SEED) >> (32*k);
                axi_write(12'h040 + 4*k, expw);
            end
            axi_write(12'h000, 32'hC);
            repeat(200) @(negedge aclk);
            out_ptr = 0; in_sent = 0; spill_wr = 0; spill_done = 0; abort_feed = 0;
            axi_write(12'h000, 32'h1);
            fork
                begin : feeder
                    integer j, smp;
                    for(j=0; j<`TB_N_IN && !abort_feed; j=j+1) begin
                        send_beat(in_mem[j], 8);
                        if(!abort_feed) in_sent = in_sent + 1;
                    end
                    if(utag) begin
                        // B = 1: samples 2..S only need the spilled lines back
                        while(!spill_done && !abort_feed) @(negedge aclk);
                        for(smp=2; smp<=`TB_S && !abort_feed; smp=smp+1)
                            for(j=0; j<spill_wr && !abort_feed; j=j+1) send_beat(spill_mem[j], 8);
                    end
                end
                begin
                    while(!irq) @(negedge aclk);
                    abort_feed = 1;
                end
            join
            // 4. Let the output buffer drain
            timeout = 0;
            axi_read(12'h030, r);
            while(out_ptr < r && timeout < 20000) begin @(negedge aclk); timeout = timeout + 1; end

            // 5. Checks through the registers
            if(out_ptr != r) err("output beats received", out_ptr, r);
            if(!ee && out_ptr != `TB_N_OUT) err("output beats", out_ptr, `TB_N_OUT);
            if(in_sent != `TB_N_IN) err("input beats", in_sent, `TB_N_IN);
            axi_read(12'h034, r);
            if(r != spill_wr) err("SPILL_CNT", spill_wr, r);
            axi_read(12'h004, r);
            if(r[10:0] !== {3'b000, 3'b000, 1'b0, r[3], 3'b110}) err("STATUS", r, 6);
            if($test$plusargs("expect_ee") && !r[3]) err("early exit not taken", 0, 1);
            if($test$plusargs("expect_spill") && spill_wr == 0) err("no line spilled", 0, 1);
            axi_read(12'h084, exp_s);
            if(!ee && exp_s != `TB_S) err("SAMPLES", exp_s, `TB_S);
            if(exp_s < 1 || exp_s > `TB_S) exp_s = `TB_S;
            exp_mean = res_mem[2*(exp_s-1)];
            exp_var = res_mem[2*(exp_s-1)+1];
            for(k=0; k<PF/4; k=k+1) begin
                axi_read(12'h100 + 4*k, r);
                if(r !== exp_mean[k*32 +: 32]) err("MEAN word", r, exp_mean[k*32 +: 32]);
            end
            for(k=0; k<PF/2; k=k+1) begin
                axi_read(12'h180 + 4*k, r);
                if(r !== exp_var[k*32 +: 32]) err("VAR word", r, exp_var[k*32 +: 32]);
            end
            axi_read(12'h404 + 16*`TB_N, r);
            if(r == 0) err("compute cycle counter of the last layer", r, 1);
            axi_read(12'h098, r);
            $display("[INFO] run %0d: %0d cycles, %0d samples, %0d output beats, %0d spilled lines, paused for %0d compute cycles so far",
                     run+1, r, exp_s, out_ptr, spill_wr, stall_cycles);
            axi_write(12'h00C, 1);
            @(negedge aclk);
            if(irq) err("irq after clearing", 1, 0);
        end
        if(stall_cycles == 0) err("the output buffer never filled up", 0, 1);

        if(error_count == 0) $display("   ALL AXI SYSTEM TEST CASES PASSED PERFECTLY! (0 ERRORS)");
        else $display("   TESTBENCH COMPLETED WITH %0d ERRORS.", error_count);
        $finish;
    end

endmodule
