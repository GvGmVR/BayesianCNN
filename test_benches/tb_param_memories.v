`timescale 1ns / 1ps
//==============================================================================
// Testbench: tb_param_memories.v
// Unit test for the Step 2 storage blocks:
//   - weight_memory      at PC = PF = 16 and PC = PF = 64 (one read per cycle,
//                        1-cycle latency, writes while reading)
//   - quant_param_memory at PF = 16 (per-entry write, per-row parallel read)
//   - layer_desc_table   (write all entries, read back on both ports)
// Every read is compared with a reference copy kept in the testbench.
//==============================================================================
`include "bcnn_pkg.vh"

module tb_param_memories;

    localparam DW = `DATA_WIDTH;
    localparam WD = 256;              // weight words used by the test
    localparam WAW = $clog2(WD);
    localparam BD = 256;              // bias entries used by the test
    localparam BAW = $clog2(BD);
    localparam LW = 4;                // descriptor table: 16 layers
    localparam DESCW = `DESC_WIDTH;

    reg clk;
    always #2.27 clk = ~clk;

    integer error_count, i, j, k, f, r, nread;

    //--------------------------------------------------------------------------
    // Weight memory, PC = PF = 16 and PC = PF = 64
    //--------------------------------------------------------------------------
    reg w_wr_en, w_rd_en;
    reg [5:0] w_wr_bank;
    reg [WAW-1:0] w_wr_addr, w_rd_addr;
    reg [(64*DW)-1:0] w_wr_data;
    wire [(16*16*DW)-1:0] rd16;
    wire [(64*64*DW)-1:0] rd64;

    weight_memory #(.PC(16), .PF(16), .WEIGHT_DEPTH(WD)) u_w16 (
        .clk(clk), .wr_en(w_wr_en && (w_wr_bank < 16)), .wr_bank(w_wr_bank[3:0]), .wr_addr(w_wr_addr),
        .wr_data(w_wr_data[0 +: 16*DW]), .rd_en(w_rd_en), .rd_addr(w_rd_addr), .rd_data(rd16));
    weight_memory #(.PC(64), .PF(64), .WEIGHT_DEPTH(WD)) u_w64 (
        .clk(clk), .wr_en(w_wr_en), .wr_bank(w_wr_bank), .wr_addr(w_wr_addr),
        .wr_data(w_wr_data), .rd_en(w_rd_en), .rd_addr(w_rd_addr), .rd_data(rd64));

    // Reference: one 64-byte word per (bank, address); the 16-wide DUT keeps the low 16 bytes
    reg [(64*DW)-1:0] wref [0:64*WD-1];

    function [(64*DW)-1:0] wpat(input integer bank, input integer addr, input integer gen);
        integer b;
        begin
            for(b=0; b<64; b=b+1) wpat[b*DW +: DW] = (bank*37 + addr*11 + b*5 + gen*91) & 8'hFF;
        end
    endfunction

    //--------------------------------------------------------------------------
    // Scale / bias memory, PF = 16
    //--------------------------------------------------------------------------
    reg b_wr_en, b_rd_en;
    reg [BAW-1:0] b_wr_addr;
    reg signed [15:0] b_wr_scale;
    reg signed [31:0] b_wr_bias;
    reg [BAW-5:0] b_rd_row;
    wire [(16*16)-1:0] scale_vec;
    wire [(16*32)-1:0] bias_vec;

    quant_param_memory #(.PF(16), .BIAS_DEPTH(BD)) u_qp (
        .clk(clk), .wr_en(b_wr_en), .wr_addr(b_wr_addr), .wr_scale(b_wr_scale), .wr_bias(b_wr_bias),
        .rd_en(b_rd_en), .rd_row(b_rd_row), .scale_vec(scale_vec), .bias_vec(bias_vec));

    reg signed [15:0] sref [0:BD-1];
    reg signed [31:0] bref [0:BD-1];

    //--------------------------------------------------------------------------
    // Descriptor table
    //--------------------------------------------------------------------------
    reg d_wr_en;
    reg [LW-1:0] d_wr_addr, d_rd_a, d_rd_b;
    reg [DESCW-1:0] d_wr_data;
    wire [DESCW-1:0] d_a, d_b;
    reg [DESCW-1:0] dref [0:(1<<LW)-1];

    layer_desc_table #(.LAYER_CNT_WIDTH(LW)) u_desc (
        .clk(clk), .wr_en(d_wr_en), .wr_addr(d_wr_addr), .wr_data(d_wr_data),
        .rd_addr_a(d_rd_a), .rd_data_a(d_a), .rd_addr_b(d_rd_b), .rd_data_b(d_b));

    // Pipelined read check for the weight memories: address issued at one
    // negedge, data compared at the next negedge
    reg chk_pending;
    reg [WAW-1:0] chk_addr;

    task check_weight_read(input [WAW-1:0] a);
        integer bb;
        begin
            for(bb=0; bb<64; bb=bb+1) begin
                if(rd64[bb*64*DW +: 64*DW] !== wref[bb*WD + a]) begin
                    $display("[ERROR] PF=64 bank %0d addr %0d mismatch", bb, a);
                    error_count = error_count + 1;
                end
                if(bb < 16 && rd16[bb*16*DW +: 16*DW] !== wref[bb*WD + a][0 +: 16*DW]) begin
                    $display("[ERROR] PF=16 bank %0d addr %0d mismatch", bb, a);
                    error_count = error_count + 1;
                end
            end
            nread = nread + 1;
        end
    endtask

    initial begin
        clk = 0;
        error_count = 0;
        nread = 0;
        w_wr_en = 0; w_rd_en = 0; w_wr_bank = 0; w_wr_addr = 0; w_rd_addr = 0; w_wr_data = 0;
        b_wr_en = 0; b_rd_en = 0; b_wr_addr = 0; b_wr_scale = 0; b_wr_bias = 0; b_rd_row = 0;
        d_wr_en = 0; d_wr_addr = 0; d_rd_a = 0; d_rd_b = 0; d_wr_data = 0;
        $display("===== STEP 2 STORAGE UNIT TEST (weight / scale-bias / descriptor memories) =====");

        // TEST 1: fill every bank and word of both weight memories, then read every word
        for(i=0; i<64; i=i+1) begin
            for(j=0; j<WD; j=j+1) begin
                @(negedge clk);
                w_wr_en = 1; w_wr_bank = i; w_wr_addr = j;
                w_wr_data = wpat(i, j, 0);
                wref[i*WD + j] = w_wr_data;
            end
        end
        @(negedge clk);
        w_wr_en = 0;
        for(j=0; j<WD; j=j+1) begin
            w_rd_en = 1; w_rd_addr = j;
            @(negedge clk);
            check_weight_read(j);
        end
        w_rd_en = 0;
        if(error_count == 0) $display("[TEST 1 PASSED] %0d words x 16 / 64 banks written and read back (1-cycle latency).", WD);

        // TEST 2: host writes while the compute port reads (dual port)
        k = error_count;
        for(j=0; j<WD; j=j+1) begin
            // read word j, while rewriting word (j+128) mod WD of bank j mod 64
            w_rd_en = 1; w_rd_addr = j;
            w_wr_en = 1; w_wr_bank = j % 64; w_wr_addr = (j + 128) % WD;
            w_wr_data = wpat(j % 64, (j + 128) % WD, 1);
            @(negedge clk);
            check_weight_read(j);
            wref[(j % 64)*WD + (j + 128) % WD] = w_wr_data;
        end
        w_rd_en = 0; w_wr_en = 0;
        if(error_count == k) $display("[TEST 2 PASSED] Reads stay correct while the host writes other words.");

        // TEST 3: scale / bias memory
        k = error_count;
        for(i=0; i<BD; i=i+1) begin
            @(negedge clk);
            b_wr_en = 1; b_wr_addr = i;
            b_wr_scale = (i * 7) - 900;
            b_wr_bias = (i * 12345) - 1000000;
            sref[i] = b_wr_scale;
            bref[i] = b_wr_bias;
        end
        @(negedge clk);
        b_wr_en = 0;
        for(r=0; r<BD/16; r=r+1) begin
            b_rd_en = 1; b_rd_row = r;
            @(negedge clk);
            for(f=0; f<16; f=f+1) begin
                if($signed(scale_vec[f*16 +: 16]) !== sref[r*16+f] || $signed(bias_vec[f*32 +: 32]) !== bref[r*16+f]) begin
                    $display("[ERROR] Scale/bias row %0d filter %0d mismatch", r, f);
                    error_count = error_count + 1;
                end
            end
        end
        b_rd_en = 0;
        if(error_count == k) $display("[TEST 3 PASSED] %0d per-filter scale/bias entries read back row by row.", BD);

        // TEST 4: descriptor table, both read ports
        k = error_count;
        for(i=0; i<(1<<LW); i=i+1) begin
            @(negedge clk);
            d_wr_en = 1; d_wr_addr = i;
            d_wr_data = {5{i[7:0] * 8'd29 + 8'd3, 24'hA5C3F0 ^ i}};
            dref[i] = d_wr_data;
        end
        @(negedge clk);
        d_wr_en = 0;
        for(i=0; i<(1<<LW); i=i+1) begin
            d_rd_a = i; d_rd_b = (1<<LW) - 1 - i;
            #1;
            if(d_a !== dref[i] || d_b !== dref[(1<<LW)-1-i]) begin
                $display("[ERROR] Descriptor %0d read back wrong", i);
                error_count = error_count + 1;
            end
        end
        if(error_count == k) $display("[TEST 4 PASSED] %0d descriptors read back on both ports.", 1<<LW);

        if(error_count == 0) begin
            $display("   ALL PARAM MEMORY TEST CASES PASSED PERFECTLY! (0 ERRORS)");
        end else begin
            $display("   TESTBENCH COMPLETED WITH %0d ERRORS.", error_count);
        end
        $finish;
    end

endmodule
