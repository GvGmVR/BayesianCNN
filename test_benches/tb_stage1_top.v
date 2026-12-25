`timescale 1ns/1ps
//==============================================================================
// Testbench: tb_stage1_top.v
// Unit test of Stage 1 (smart_data_buffer: ingress engine, RAG, ping/pong
// banks, read-path padding and ReLU) against the Python reference
// (scripts/dronet_golden.py --rag-test --out sim/rag_test).
//
// For each case the testbench
//   1. streams H_in x W_in x C_tiles beats into the write bank in
//      (c_tile, h, w) order with a known pattern,
//   2. flips the ping/pong select and starts the layer,
//   3. checks every read against the reference: pad flag, bank address,
//      weight address, filter tile and window_done (the RAG outputs are
//      probed in the read cycle), and checks the data returned one cycle
//      later: zero for padded taps, ReLU(value) when relu_in, else the value
//      written to that address,
//   4. checks the number of reads and the layer_done strobe.
// Cases: 3x3 s1 pad1 with 2 filter tiles, 5x5 s2 pad2, 3x3 s2 pad1 with
// relu_in, 1x1 s2 with 3 tiles, 7x7 pad3 on a 5x5 map, a row strip, a
// full-map (FC) kernel and stride 4.
//==============================================================================
`include "bcnn_pkg.vh"
`include "rag_cfg.vh"

module tb_stage1_top;

    localparam DW = `DATA_WIDTH;
    localparam PC = 4;
    localparam PF = 2;
    localparam RAM_DEPTH = 256;
    localparam AW = $clog2(RAM_DEPTH);
    localparam WAW = `WEIGHT_ADDR_WIDTH;

    reg clk, rst_n;
    always #2.27 clk = ~clk;

    reg ping_pong_sel, start_ingress, start_compute, relu_in;
    // Random pauses: the read sequence must be the same with and without them
    reg stall;
    integer stall_seed;
    initial begin stall = 0; stall_seed = 7; end
    always @(negedge clk) stall = ({$random(stall_seed)} % 4) == 0;
    reg dram_valid;
    reg [(PC*DW)-1:0] dram_data_in;
    reg [15:0] H_in, W_in, H_out, W_out;
    reg [9:0] C_tiles, F_tiles;
    reg [3:0] KH, KW;
    reg [2:0] stride, pad_top, pad_left;
    reg [WAW-1:0] w_base;

    wire dram_ready, ingress_done, ingress_busy;
    wire re_b_valid, window_done, layer_done, read_issue, last_window;
    wire [WAW-1:0] w_addr;
    wire [9:0] f_tile;
    wire [(PF*PC*DW)-1:0] pe_data_out;

    smart_data_buffer #(
        .DATA_WIDTH(DW), .RAM_DEPTH(RAM_DEPTH), .PC(PC), .PV(1), .PF(PF), .WADDR_WIDTH(WAW)
    ) dut (
        .clk(clk), .rst_n(rst_n), .ping_pong_sel(ping_pong_sel),
        .start_ingress(start_ingress), .ing_H(H_in), .ing_W(W_in), .ing_C_tiles(C_tiles),
        .dram_valid(dram_valid), .dram_data_in(dram_data_in), .dram_ready(dram_ready),
        .ingress_done(ingress_done), .ingress_busy(ingress_busy),
        .start_compute(start_compute), .stall(stall), .H_in(H_in), .W_in(W_in), .C_tiles(C_tiles),
        .H_out(H_out), .W_out(W_out), .F_tiles(F_tiles), .KH(KH), .KW(KW), .stride(stride),
        .pad_top(pad_top), .pad_left(pad_left), .w_base(w_base), .relu_in(relu_in),
        .re_b_valid(re_b_valid), .window_done(window_done), .layer_done(layer_done),
        .read_issue(read_issue), .last_window(last_window), .w_addr(w_addr), .f_tile(f_tile),
        .pe_data_out(pe_data_out)
    );

    reg [`DESC_WIDTH-1:0] cfg_mem [0:`RAG_NCASES-1];
    reg [47:0] exp_mem [0:`RAG_NREADS-1];
    reg [31:0] cnt_mem [0:`RAG_NCASES-1];

    integer error_count, case_errors, cs, i, rd_ptr, case_base, case_reads, nreads, ndone, lane, beat;
    reg checking;
    reg [47:0] e;
    reg exp_pad_d1;
    reg [AW-1:0] exp_addr_d1;
    reg exp_valid_d1;

    // Data pattern written at bank address a, lane l (signed, includes negatives)
    function [DW-1:0] pat(input integer a, input integer l);
        begin
            pat = ((a * 13 + l * 29 + 7) % 251) - 125;
        end
    endfunction

    // Read-cycle checks (RAG outputs) and data-cycle checks (one cycle later)
    always @(posedge clk) begin
        if(checking) begin
            // data of the previous read
            if(exp_valid_d1) begin
                if(!re_b_valid) begin
                    $display("[ERROR] case %0d: re_b_valid missing", cs);
                    case_errors = case_errors + 1;
                end
                for(lane=0; lane<PC; lane=lane+1) begin
                    e[7:0] = exp_pad_d1 ? 8'd0 : pat(exp_addr_d1, lane);
                    if(relu_in && e[7]) e[7:0] = 8'd0;
                    if(pe_data_out[lane*DW +: DW] !== e[7:0] || pe_data_out[(PC+lane)*DW +: DW] !== e[7:0]) begin
                        if(case_errors < 5)
                            $display("[ERROR] case %0d read %0d lane %0d: data %0d, expected %0d", cs, nreads-1, lane,
                                     $signed(pe_data_out[lane*DW +: DW]), $signed(e[7:0]));
                        case_errors = case_errors + 1;
                    end
                end
            end
            exp_valid_d1 = 1'b0;
            if(read_issue) begin
                if(nreads >= case_reads) begin
                    $display("[ERROR] case %0d: extra read", cs);
                    case_errors = case_errors + 1;
                end else begin
                    e = exp_mem[case_base + nreads];
                    if(dut.rag_pad !== e[20] || (!e[20] && dut.rag_addr_b !== e[19:0]) || w_addr !== e[36:21] ||
                       f_tile !== e[46:37] || dut.rag_window_done !== e[47]) begin
                        if(case_errors < 5)
                            $display("[ERROR] case %0d read %0d: pad %b addr %0d w_addr %0d tile %0d wd %b, expected pad %b addr %0d w_addr %0d tile %0d wd %b",
                                     cs, nreads, dut.rag_pad, dut.rag_addr_b, w_addr, f_tile, dut.rag_window_done,
                                     e[20], e[19:0], e[36:21], e[46:37], e[47]);
                        case_errors = case_errors + 1;
                    end
                    exp_pad_d1 = e[20];
                    exp_addr_d1 = e[19:0];
                    exp_valid_d1 = 1'b1;
                end
                nreads = nreads + 1;
            end
            if(layer_done) ndone = ndone + 1;
        end
    end

    initial begin
        clk = 0; rst_n = 0;
        ping_pong_sel = 0; start_ingress = 0; start_compute = 0; relu_in = 0;
        dram_valid = 0; dram_data_in = 0;
        H_in = 0; W_in = 0; H_out = 0; W_out = 0; C_tiles = 0; F_tiles = 0;
        KH = 0; KW = 0; stride = 0; pad_top = 0; pad_left = 0; w_base = 0;
        checking = 0; exp_valid_d1 = 0; error_count = 0;
        $readmemh(`RAG_F_CFG, cfg_mem);
        $readmemh(`RAG_F_EXP, exp_mem);
        $readmemh(`RAG_F_CNT, cnt_mem);
        $display("===== STAGE 1 (INGRESS + RAG + BANKS) TESTBENCH: %0d cases vs Python reference =====", `RAG_NCASES);
        #20 rst_n = 1;

        case_base = 0;
        for(cs=0; cs<`RAG_NCASES; cs=cs+1) begin
            case_errors = 0;
            case_reads = cnt_mem[cs];
            H_in = cfg_mem[cs][`DESC_H_IN +: 16];
            W_in = cfg_mem[cs][`DESC_W_IN +: 16];
            H_out = cfg_mem[cs][`DESC_H_OUT +: 16];
            W_out = cfg_mem[cs][`DESC_W_OUT +: 16];
            C_tiles = cfg_mem[cs][`DESC_C_TILES +: 10];
            F_tiles = cfg_mem[cs][`DESC_F_TILES +: 10];
            KH = cfg_mem[cs][`DESC_KH +: 4];
            KW = cfg_mem[cs][`DESC_KW +: 4];
            stride = cfg_mem[cs][`DESC_STRIDE +: 3];
            pad_top = cfg_mem[cs][`DESC_PAD_T +: 3];
            pad_left = cfg_mem[cs][`DESC_PAD_L +: 3];
            w_base = cfg_mem[cs][`DESC_W_BASE +: 16];
            relu_in = cfg_mem[cs][`DESC_RELU_IN];

            // 1. Ingress into the write bank, (c_tile, h, w) order: beat b -> address b
            @(negedge clk); start_ingress = 1;
            @(negedge clk); start_ingress = 0;
            beat = 0;
            while(beat < H_in * W_in * C_tiles) begin
                for(lane=0; lane<PC; lane=lane+1) dram_data_in[lane*DW +: DW] = pat(beat, lane);
                dram_valid = 1;
                @(posedge clk);
                if(dram_ready) beat = beat + 1;
                @(negedge clk);
            end
            dram_valid = 0;
            while(ingress_busy) @(negedge clk);
            if(dut.u_engine.addr_a !== beat - 1) begin
                $display("[ERROR] case %0d: last ingress address %0d, expected %0d", cs, dut.u_engine.addr_a, beat - 1);
                case_errors = case_errors + 1;
            end

            // 2. Read the bank just written
            @(negedge clk); ping_pong_sel = ~ping_pong_sel;
            nreads = 0; ndone = 0; checking = 1;
            @(negedge clk); start_compute = 1;
            @(negedge clk); start_compute = 0;
            i = 0;
            while(ndone == 0 && i < 20000) begin
                @(negedge clk);
                i = i + 1;
            end
            repeat(3) @(negedge clk);
            checking = 0;
            if(nreads != case_reads || ndone != 1) begin
                $display("[ERROR] case %0d: %0d reads / %0d layer_done, expected %0d / 1", cs, nreads, ndone, case_reads);
                case_errors = case_errors + 1;
            end
            if(case_errors == 0)
                $display("[CASE %0d PASSED] %0dx%0dx%0d -> %0dx%0d, %0d tiles, k%0dx%0d s%0d pad t%0d l%0d%s: %0d reads exact",
                         cs, H_in, W_in, C_tiles, H_out, W_out, F_tiles, KH, KW, stride, pad_top, pad_left,
                         relu_in ? " relu_in" : "", case_reads);
            error_count = error_count + case_errors;
            case_base = case_base + case_reads;
        end

        if(error_count == 0) begin
            $display("   ALL STAGE 1 TEST CASES PASSED PERFECTLY! (0 ERRORS)");
        end else begin
            $display("   TESTBENCH COMPLETED WITH %0d ERRORS.", error_count);
        end
        $finish;
    end

endmodule
