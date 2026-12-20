`timescale 1ns / 1ps
//==============================================================================
// Testbench: tb_adder_tree.v
// Unit test for the generic adder tree (D4) at PC = 8, 16, 32, 64 and at two
// non-power-of-two sizes (PC = 3, 20). Random signed 16-bit products are summed
// by each DUT and compared with a reference loop sum. Corner vectors (all
// maximum / all minimum products) check that the default output width never
// overflows.
//==============================================================================
`include "bcnn_pkg.vh"

module tb_adder_tree;

    localparam IW = `MULT_OUT_WIDTH;
    localparam NVEC = 500;

    reg clk;
    integer error_count, v, k;

    reg [(64*IW)-1:0] vec;

    wire signed [IW+3-1:0] s8;
    wire signed [IW+4-1:0] s16;
    wire signed [IW+5-1:0] s32;
    wire signed [IW+6-1:0] s64;
    wire signed [IW+2-1:0] s3;
    wire signed [IW+5-1:0] s20;

    adder_tree #(.PC(8),  .IN_WIDTH(IW)) u8  (.prod_vec(vec[0 +: 8*IW]),  .sum_out(s8));
    adder_tree #(.PC(16), .IN_WIDTH(IW)) u16 (.prod_vec(vec[0 +: 16*IW]), .sum_out(s16));
    adder_tree #(.PC(32), .IN_WIDTH(IW)) u32 (.prod_vec(vec[0 +: 32*IW]), .sum_out(s32));
    adder_tree #(.PC(64), .IN_WIDTH(IW)) u64 (.prod_vec(vec[0 +: 64*IW]), .sum_out(s64));
    adder_tree #(.PC(3),  .IN_WIDTH(IW)) u3  (.prod_vec(vec[0 +: 3*IW]),  .sum_out(s3));
    adder_tree #(.PC(20), .IN_WIDTH(IW)) u20 (.prod_vec(vec[0 +: 20*IW]), .sum_out(s20));

    function integer ref_sum(input integer n);
        integer i;
        begin
            ref_sum = 0;
            for(i=0; i<n; i=i+1) ref_sum = ref_sum + $signed(vec[i*IW +: IW]);
        end
    endfunction

    task check(input integer n, input integer got);
        integer e;
        begin
            e = ref_sum(n);
            if(got !== e) begin
                $display("[ERROR] PC=%0d vector %0d: got %0d, expected %0d", n, v, got, e);
                error_count = error_count + 1;
            end
        end
    endtask

    task check_all;
        begin
            #1;
            check(8, s8); check(16, s16); check(32, s32); check(64, s64);
            check(3, s3); check(20, s20);
        end
    endtask

    initial begin
        error_count = 0;
        $display("===== ADDER TREE UNIT TEST (PC = 3, 8, 16, 20, 32, 64) =====");
        // Corner cases: largest positive and negative INT8 x INT8 products
        v = -1;
        for(k=0; k<64; k=k+1) vec[k*IW +: IW] = 16'sd16384;   // 128 * 128
        check_all;
        v = -2;
        for(k=0; k<64; k=k+1) vec[k*IW +: IW] = -16'sd16256;  // -128 * 127
        check_all;
        // Random products of two INT8 values
        for(v=0; v<NVEC; v=v+1) begin
            for(k=0; k<64; k=k+1) vec[k*IW +: IW] = ($random % 128) * ($random % 129);
            check_all;
        end
        if(error_count == 0) begin
            $display("[TEST 1 PASSED] %0d random vectors + 2 corner vectors bit-exact at every PC.", NVEC);
            $display("   ALL ADDER TREE TEST CASES PASSED PERFECTLY! (0 ERRORS)");
        end else begin
            $display("   TESTBENCH COMPLETED WITH %0d ERRORS.", error_count);
        end
        $finish;
    end

endmodule
