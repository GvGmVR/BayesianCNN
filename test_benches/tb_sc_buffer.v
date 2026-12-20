//==============================================================================
// Testbench: tb_sc_buffer.v
// Unit test of the shortcut (SC) buffer (rtl/stage4_functional/sc_buffer.v).
//   Test 1: write 37 random beats with random gaps, read them back in order
//           with random gaps (first-word fall-through), check wr_count.
//   Test 2: read the same data a second time (rd_restart rewinds the reader).
//   Test 3: wr_restart starts a new map; the new data replaces the old one.
//   Test 4: writing past SC_DEPTH sets the sticky overflow flag and keeps the
//           stored data.
// Stimulus changes on the falling edge.
//==============================================================================

`timescale 1ns / 1ps
`include "bcnn_pkg.vh"

module tb_sc_buffer;

    localparam DW = `DATA_WIDTH;
    localparam PF = 16;
    localparam PV = 1;
    localparam LW = PF*PV*DW;
    localparam DEPTH = 40;
    localparam AW = $clog2(DEPTH + 1);

    reg clk, rst_n;
    reg wr_restart, wr_en, rd_restart, rd_next;
    reg [LW-1:0] wr_data;
    wire [LW-1:0] rd_data;
    wire [AW-1:0] wr_count;
    wire overflow;

    sc_buffer #(
        .DATA_WIDTH(DW), .PF(PF), .PV(PV), .SC_DEPTH(DEPTH)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .wr_restart(wr_restart), .wr_en(wr_en), .wr_data(wr_data),
        .rd_restart(rd_restart), .rd_next(rd_next),
        .rd_data(rd_data), .wr_count(wr_count), .overflow(overflow)
    );

    always #5 clk = ~clk;

    reg [LW-1:0] ref_mem [0:63];
    integer errors, i, k;

    function [LW-1:0] rand_beat(input integer dummy);
        integer j;
        begin
            for(j=0; j<LW/32; j=j+1) rand_beat[j*32 +: 32] = $random;
        end
    endfunction

    task write_map(input integer n);
        begin
            @(negedge clk);
            wr_restart = 1'b1;
            @(negedge clk);
            wr_restart = 1'b0;
            for(i=0; i<n; i=i+1) begin
                ref_mem[i] = rand_beat(0);
                wr_data = ref_mem[i];
                wr_en = 1'b1;
                @(negedge clk);
                wr_en = 1'b0;
                if(($random & 3) == 0) @(negedge clk);
            end
        end
    endtask

    task read_map(input integer n, input integer test_no);
        begin
            @(negedge clk);
            rd_restart = 1'b1;
            @(negedge clk);
            rd_restart = 1'b0;
            for(i=0; i<n; i=i+1) begin
                if(($random & 3) == 0) @(negedge clk);
                if(rd_data !== ref_mem[i]) begin
                    if(errors < 10) $display("[ERROR] Test %0d beat %0d: got %h expected %h", test_no, i, rd_data, ref_mem[i]);
                    errors = errors + 1;
                end
                rd_next = 1'b1;
                @(negedge clk);
                rd_next = 1'b0;
            end
        end
    endtask

    initial begin
        clk = 0; rst_n = 0;
        wr_restart = 0; wr_en = 0; rd_restart = 0; rd_next = 0; wr_data = 0;
        errors = 0;
        repeat(3) @(negedge clk);
        rst_n = 1;

        $display("   STARTING SC BUFFER TESTBENCH (PF=%0d, depth %0d)", PF, DEPTH);

        // Test 1
        write_map(37);
        if(wr_count !== 37) begin
            $display("[ERROR] Test 1: wr_count %0d, expected 37", wr_count);
            errors = errors + 1;
        end
        read_map(37, 1);
        $display("[TEST 1] Write 37 beats, read back in order: %0d errors so far", errors);

        // Test 2
        read_map(37, 2);
        $display("[TEST 2] Second read of the same map: %0d errors so far", errors);

        // Test 3
        write_map(12);
        if(wr_count !== 12) begin
            $display("[ERROR] Test 3: wr_count %0d, expected 12", wr_count);
            errors = errors + 1;
        end
        read_map(12, 3);
        $display("[TEST 3] wr_restart and a new 12-beat map: %0d errors so far", errors);

        // Test 4
        if(overflow !== 1'b0) begin
            $display("[ERROR] Test 4: overflow set before any overflow");
            errors = errors + 1;
        end
        write_map(DEPTH + 3);
        if(overflow !== 1'b1 || wr_count !== DEPTH) begin
            $display("[ERROR] Test 4: overflow=%b wr_count=%0d (expected 1, %0d)", overflow, wr_count, DEPTH);
            errors = errors + 1;
        end
        read_map(DEPTH, 4);
        $display("[TEST 4] Overflow past %0d beats is flagged, stored data kept: %0d errors so far", DEPTH, errors);

        if(errors == 0)
            $display("   ALL SC BUFFER TESTS PASSED PERFECTLY! (0 ERRORS)");
        else
            $display("   SC BUFFER TESTBENCH COMPLETED WITH %0d ERRORS.", errors);
        $finish;
    end

endmodule
