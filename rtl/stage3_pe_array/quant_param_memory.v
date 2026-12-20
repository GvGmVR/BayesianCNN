//==============================================================================
// Module: quant_param_memory.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: 3 - Per-filter requantization parameters (scale, bias)
//------------------------------------------------------------------------------
// Purpose:
//   Holds one INT16 scale and one INT32 bias per output filter of every layer
//   (BN folded into the conv), so the requantizer uses per-filter values.
//
// Architectural Inputs:
//   - wr_en, wr_addr, wr_scale, wr_bias : host write port, one entry per beat.
//                                         Entry e belongs to filter (e mod PF)
//                                         of row (e / PF).
//   - rd_en, rd_row                     : row = bias_base/PF + f_tile.
//
// Architectural Outputs:
//   - scale_vec, bias_vec : PF scales / biases of that row, registered.
//
// Description:
//   PF banks of BIAS_DEPTH/PF entries. The layer descriptor's bias_base must
//   be a multiple of PF, so the PF filters of one filter tile always sit in
//   one row, one per bank, and are read in parallel. The requantizer shift
//   stays per layer (descriptor field).
//==============================================================================

`include "bcnn_pkg.vh"

module quant_param_memory #(
    parameter PF = `PF,
    parameter QUANT_SCALE_WIDTH = `QUANT_SCALE_WIDTH,
    parameter QUANT_BIAS_WIDTH = `QUANT_BIAS_WIDTH,
    parameter BIAS_DEPTH = `BIAS_DEPTH,
    parameter BADDR_WIDTH = $clog2(BIAS_DEPTH),
    parameter LOG2_PF = $clog2(PF),
    parameter ROW_WIDTH = (BADDR_WIDTH > LOG2_PF) ? (BADDR_WIDTH - LOG2_PF) : 1
)(
    input wire clk,
    // Host write port
    input wire wr_en,
    input wire [BADDR_WIDTH-1:0] wr_addr,
    input wire signed [QUANT_SCALE_WIDTH-1:0] wr_scale,
    input wire signed [QUANT_BIAS_WIDTH-1:0] wr_bias,
    // Read port
    input wire rd_en,
    input wire [ROW_WIDTH-1:0] rd_row,
    output wire [(PF*QUANT_SCALE_WIDTH)-1:0] scale_vec,
    output wire [(PF*QUANT_BIAS_WIDTH)-1:0] bias_vec
);

    localparam ROWS = (BIAS_DEPTH + PF - 1) / PF;
    localparam ENTRY_W = QUANT_SCALE_WIDTH + QUANT_BIAS_WIDTH;

    wire [ROW_WIDTH-1:0] wr_row = wr_addr >> LOG2_PF;
    wire [BADDR_WIDTH-1:0] wr_lane = (PF > 1) ? (wr_addr & (PF-1)) : {BADDR_WIDTH{1'b0}};

    genvar f;
    generate
        for(f=0; f<PF; f=f+1) begin : GEN_BANK
            reg [ENTRY_W-1:0] mem [0:ROWS-1];
            reg [ENTRY_W-1:0] q;
            always @(posedge clk) begin
                if(wr_en && (wr_lane == f)) begin
                    mem[wr_row] <= {wr_scale, wr_bias};
                end
                if(rd_en) begin
                    q <= mem[rd_row];
                end
            end
            assign bias_vec[f*QUANT_BIAS_WIDTH +: QUANT_BIAS_WIDTH] = q[QUANT_BIAS_WIDTH-1:0];
            assign scale_vec[f*QUANT_SCALE_WIDTH +: QUANT_SCALE_WIDTH] = q[ENTRY_W-1:QUANT_BIAS_WIDTH];
        end
    endgenerate

endmodule
