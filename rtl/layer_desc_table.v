//==============================================================================
// Module: layer_desc_table.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: Top - Layer descriptor register file
//------------------------------------------------------------------------------
// Purpose:
//   One descriptor per layer (2^LAYER_CNT_WIDTH entries), written by the host
//   before start_inference. The controller reads the entry of the layer it is
//   about to run (including after the replay jump to layer N-B+1), so the old
//   per-layer configuration ports of bcnn_top are gone.
//
// Architectural Inputs:
//   - wr_en, wr_addr, wr_data : host write port (one full descriptor per beat).
//   - rd_addr_a, rd_addr_b    : two asynchronous read ports (current layer and
//                               the layer being ingressed, which may be the
//                               next one when its input is prefetched).
//
// Architectural Outputs:
//   - rd_data_a, rd_data_b    : descriptors; field layout in bcnn_pkg.vh.
//
// Description:
//   Small register file (LUT-RAM on an FPGA). Reads are combinational; the
//   controller latches the fields it needs when a layer starts.
//==============================================================================

`include "bcnn_pkg.vh"

module layer_desc_table #(
    parameter LAYER_CNT_WIDTH = `LAYER_CNT_WIDTH,
    parameter DESC_WIDTH = `DESC_WIDTH
)(
    input wire clk,
    input wire wr_en,
    input wire [LAYER_CNT_WIDTH-1:0] wr_addr,
    input wire [DESC_WIDTH-1:0] wr_data,
    input wire [LAYER_CNT_WIDTH-1:0] rd_addr_a,
    output wire [DESC_WIDTH-1:0] rd_data_a,
    input wire [LAYER_CNT_WIDTH-1:0] rd_addr_b,
    output wire [DESC_WIDTH-1:0] rd_data_b
);

    localparam DEPTH = 1 << LAYER_CNT_WIDTH;

    reg [DESC_WIDTH-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if(wr_en) begin
            mem[wr_addr] <= wr_data;
        end
    end

    assign rd_data_a = mem[rd_addr_a];
    assign rd_data_b = mem[rd_addr_b];

endmodule
