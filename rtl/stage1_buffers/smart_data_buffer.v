//==============================================================================
// Module: smart_data_buffer.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: 1 - Top Data Memory Wrapper
//------------------------------------------------------------------------------
// Purpose:
//   Feature data memory subsystem: ingress DMA, read address generator,
//   ping/pong bank arrays, crossbar and tree fan-out.
//
// Architectural Inputs:
//   - ping_pong_sel : 0 = write ping / read pong, 1 = write pong / read ping.
//   - start_ingress, ing_H, ing_W, ing_C_tiles, dram_valid, dram_data_in :
//                     ingress of one map (strip) into the WRITE bank. The
//                     geometry is separate from the compute geometry so the
//                     next strip can be loaded while the current one computes.
//   - start_compute and the compute geometry (H_in, W_in, C_tiles, H_out,
//     W_out, F_tiles, KH, KW, stride, pad_top, pad_left, w_base) : layer
//                     computed from the READ bank.
//   - relu_in       : zero negative input values on the read path.
//
// Architectural Outputs:
//   - pe_data_out   : PF x PV x PC bytes to the PE (one cycle after the read).
//   - re_b_valid, window_done : aligned with pe_data_out.
//   - read_issue, w_addr, f_tile, last_window, layer_done : aligned with the
//                     read request (one cycle earlier). The weight memory and
//                     the scale/bias pipeline use these, so their registered
//                     outputs line up with the data.
//   - dram_ready, ingress_done, ingress_busy : ingress handshake.
//
// Description:
//   Padded taps (pad = 1 from the RAG) still use a read slot; the pad flag is
//   delayed by the BRAM latency and the returned data is forced to zero. With
//   relu_in the read data is clamped at zero (ReLU applied to a block input
//   that also feeds a shortcut, as in a ResNet block).
//==============================================================================

`include "bcnn_pkg.vh"

module smart_data_buffer #(
    parameter DATA_WIDTH       = `DATA_WIDTH,
    parameter RAM_DEPTH        = `RAM_DEPTH,
    parameter ADDR_WIDTH       = $clog2(RAM_DEPTH),
    parameter DIM_WIDTH        = `DIM_WIDTH,
    parameter TILE_CNT_WIDTH   = `TILE_CNT_WIDTH,
    parameter KERNEL_DIM_WIDTH = `KERNEL_DIM_WIDTH,
    parameter STRIDE_WIDTH     = `STRIDE_WIDTH,
    parameter PAD_WIDTH        = `PAD_WIDTH,
    parameter WADDR_WIDTH      = `WEIGHT_ADDR_WIDTH,
    parameter PC               = `PC,
    parameter PV               = `PV,
    parameter PF               = `PF
)(
    input wire clk, rst_n,
    input wire ping_pong_sel,

    // Ingress (write bank)
    input wire start_ingress,
    input wire [DIM_WIDTH-1:0] ing_H,
    input wire [DIM_WIDTH-1:0] ing_W,
    input wire [TILE_CNT_WIDTH-1:0] ing_C_tiles,
    input wire dram_valid,
    input wire [(PC*DATA_WIDTH)-1:0] dram_data_in,
    output wire dram_ready,
    output wire ingress_done,
    output wire ingress_busy,

    // Compute (read bank)
    input wire start_compute,
    input wire stall,                          // pauses the read address generator
    input wire [DIM_WIDTH-1:0] H_in,
    input wire [DIM_WIDTH-1:0] W_in,
    input wire [TILE_CNT_WIDTH-1:0] C_tiles,
    input wire [DIM_WIDTH-1:0] H_out,
    input wire [DIM_WIDTH-1:0] W_out,
    input wire [TILE_CNT_WIDTH-1:0] F_tiles,
    input wire [KERNEL_DIM_WIDTH-1:0] KH,
    input wire [KERNEL_DIM_WIDTH-1:0] KW,
    input wire [STRIDE_WIDTH-1:0] stride,
    input wire [PAD_WIDTH-1:0] pad_top,
    input wire [PAD_WIDTH-1:0] pad_left,
    input wire [WADDR_WIDTH-1:0] w_base,
    input wire relu_in,

    output wire re_b_valid,
    output wire window_done,
    output wire layer_done,
    output wire read_issue,
    output wire last_window,
    output wire [WADDR_WIDTH-1:0] w_addr,
    output wire [TILE_CNT_WIDTH-1:0] f_tile,
    output wire [(PF*PV*PC*DATA_WIDTH)-1:0] pe_data_out
);

    // Ingress write bus
    wire [(PV*PC)-1:0] ing_we_a;
    wire [ADDR_WIDTH-1:0] ing_addr_a;
    wire [(PV*PC*DATA_WIDTH)-1:0] ing_din_a;

    // RAG
    wire [ADDR_WIDTH-1:0] rag_addr_b;
    wire rag_re_b, rag_pad, rag_window_done;

    // Read strobes delayed by the BRAM latency
    reg rag_re_b_d1, rag_window_done_d1, rag_pad_d1;

    wire [(PV*PC*DATA_WIDTH)-1:0] raw_ram_out;
    wire [(PV*PC*DATA_WIDTH)-1:0] aligned_ram_out;
    reg  [(PV*PC*DATA_WIDTH)-1:0] read_data;

    wire [(PV*PC*DATA_WIDTH)-1:0] ping_dout_b, pong_dout_b;

    // Write one bank, read the other
    wire wr_ping = (ping_pong_sel == 1'b0);
    assign raw_ram_out = wr_ping ? pong_dout_b : ping_dout_b;

    assign re_b_valid = rag_re_b_d1;
    assign window_done = rag_window_done_d1;
    assign read_issue = rag_re_b;

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            rag_re_b_d1 <= 1'b0;
            rag_window_done_d1 <= 1'b0;
            rag_pad_d1 <= 1'b0;
        end else begin
            rag_re_b_d1 <= rag_re_b;
            rag_window_done_d1 <= rag_window_done;
            rag_pad_d1 <= rag_pad;
        end
    end

    // Read path: zero padded taps, optional ReLU on the input
    integer c;
    always @(*) begin
        for(c=0; c<PV*PC; c=c+1) begin
            if(rag_pad_d1 || (relu_in && aligned_ram_out[c*DATA_WIDTH + DATA_WIDTH-1])) begin
                read_data[c*DATA_WIDTH +: DATA_WIDTH] = {DATA_WIDTH{1'b0}};
            end else begin
                read_data[c*DATA_WIDTH +: DATA_WIDTH] = aligned_ram_out[c*DATA_WIDTH +: DATA_WIDTH];
            end
        end
    end

    data_ingress_engine #(
        .DATA_WIDTH(DATA_WIDTH),
        .ADDR_WIDTH(ADDR_WIDTH),
        .DIM_WIDTH(DIM_WIDTH),
        .TILE_CNT_WIDTH(TILE_CNT_WIDTH),
        .PC(PC),
        .PV(PV)
    ) u_engine (
        .clk(clk),
        .rst_n(rst_n),
        .start_ingress(start_ingress),
        .ingress_busy(ingress_busy),
        .ingress_done(ingress_done),
        .H(ing_H),
        .W(ing_W),
        .C_tiles(ing_C_tiles),
        .dram_valid(dram_valid),
        .dram_ready(dram_ready),
        .dram_data_in(dram_data_in),
        .we_a(ing_we_a),
        .addr_a(ing_addr_a),
        .din_a(ing_din_a)
    );

    read_addr_gen #(
        .ADDR_WIDTH(ADDR_WIDTH),
        .DIM_WIDTH(DIM_WIDTH),
        .TILE_CNT_WIDTH(TILE_CNT_WIDTH),
        .KERNEL_DIM_WIDTH(KERNEL_DIM_WIDTH),
        .STRIDE_WIDTH(STRIDE_WIDTH),
        .PAD_WIDTH(PAD_WIDTH),
        .WADDR_WIDTH(WADDR_WIDTH)
    ) u_rag (
        .clk(clk),
        .rst_n(rst_n),
        .start_layer(start_compute),
        .stall(stall),
        .H_in(H_in),
        .W_in(W_in),
        .C_tiles(C_tiles),
        .H_out(H_out),
        .W_out(W_out),
        .F_tiles(F_tiles),
        .KH(KH),
        .KW(KW),
        .stride(stride),
        .pad_top(pad_top),
        .pad_left(pad_left),
        .w_base(w_base),
        .read_addr(rag_addr_b),
        .re_b(rag_re_b),
        .pad(rag_pad),
        .w_addr(w_addr),
        .f_tile(f_tile),
        .window_done(rag_window_done),
        .last_window(last_window),
        .layer_done(layer_done)
    );

    // Ping and pong bank arrays (PV x PC banks each)
    genvar b;
    generate
        for(b=0; b<(PC*PV); b=b+1) begin : GEN_PING_PONG_RAMS
            ram_bank #(
                .DATA_WIDTH(DATA_WIDTH),
                .RAM_DEPTH(RAM_DEPTH),
                .ADDR_WIDTH(ADDR_WIDTH)
            ) u_ping_bank (
                .clk(clk),
                .rst_n(rst_n),
                .we_a(wr_ping && ing_we_a[b]),
                .addr_a(ing_addr_a),
                .din_a(ing_din_a[b*DATA_WIDTH +: DATA_WIDTH]),
                .re_b(!wr_ping && rag_re_b),
                .addr_b(rag_addr_b),
                .dout_b(ping_dout_b[b*DATA_WIDTH +: DATA_WIDTH])
            );
            ram_bank #(
                .DATA_WIDTH(DATA_WIDTH),
                .RAM_DEPTH(RAM_DEPTH),
                .ADDR_WIDTH(ADDR_WIDTH)
            ) u_pong_bank (
                .clk(clk),
                .rst_n(rst_n),
                .we_a(!wr_ping && ing_we_a[b]),
                .addr_a(ing_addr_a),
                .din_a(ing_din_a[b*DATA_WIDTH +: DATA_WIDTH]),
                .re_b(wr_ping && rag_re_b),
                .addr_b(rag_addr_b),
                .dout_b(pong_dout_b[b*DATA_WIDTH +: DATA_WIDTH])
            );
        end
    endgenerate

    crossbar_switch #(
        .DATA_WIDTH(DATA_WIDTH),
        .PC(PC),
        .PV(PV)
    ) u_crossbar (
        .clk(clk),
        .rst_n(rst_n),
        .enable(rag_re_b_d1),
        .raw_bank_data(raw_ram_out),
        .aligned_data(aligned_ram_out)
    );

    tree_fanout #(
        .DATA_WIDTH(DATA_WIDTH),
        .PC(PC),
        .PV(PV),
        .PF(PF)
    ) u_fanout (
        .data_in(read_data),
        .data_out(pe_data_out)
    );

endmodule
