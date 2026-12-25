//==============================================================================
// Module: weight_memory.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: 1 - Resident Weight Memory (replaces weight_fifo / smart_weight_buffer)
//------------------------------------------------------------------------------
// Purpose:
//   On-chip weight store for every layer of the network. Weights are written
//   once by the host and stay resident for all MC samples (no reload).
//
// Architectural Inputs:
//   - wr_en, wr_bank, wr_addr, wr_data : host write port. One beat writes PC
//                                        bytes (one filter, PC input channels)
//                                        into bank wr_bank at word wr_addr.
//   - rd_en, rd_addr                   : read port driven by the RAG.
//
// Architectural Outputs:
//   - rd_data : PF x PC bytes, registered (1-cycle latency, same as the data
//               BRAM, so data and weights reach the PE in the same cycle).
//               Filter f occupies rd_data[f*PC*DATA_WIDTH +: PC*DATA_WIDTH],
//               channel c of it the byte at c*DATA_WIDTH.
//
// Description:
//   PF banks, each a simple dual-port RAM of WEIGHT_DEPTH words x PC bytes,
//   placed in UltraRAM (ram_style).
//   Word address of a read = w_base + f_tile*steps_per_tile + step, where
//   step walks (c_tile innermost, kw, kh) inside one output window; the RAG
//   generates it. The write and read ports are independent, so the host may
//   load later layers while a layer computes.
//==============================================================================

`include "bcnn_pkg.vh"

module weight_memory #(
    parameter DATA_WIDTH = `DATA_WIDTH,
    parameter PC = `PC,
    parameter PF = `PF,
    parameter WEIGHT_DEPTH = `WEIGHT_DEPTH,
    parameter WADDR_WIDTH = $clog2(WEIGHT_DEPTH),
    parameter BANK_SEL_WIDTH = (PF > 1) ? $clog2(PF) : 1
)(
    input wire clk,
    // Host write port
    input wire wr_en,
    input wire [BANK_SEL_WIDTH-1:0] wr_bank,
    input wire [WADDR_WIDTH-1:0] wr_addr,
    input wire [(PC*DATA_WIDTH)-1:0] wr_data,
    // Compute read port
    input wire rd_en,
    input wire [WADDR_WIDTH-1:0] rd_addr,
    output wire [(PF*PC*DATA_WIDTH)-1:0] rd_data
);

    localparam WORD_W = PC*DATA_WIDTH;

    genvar f;
    generate
        for(f=0; f<PF; f=f+1) begin : GEN_BANK
            (* ram_style = "ultra" *) reg [WORD_W-1:0] mem [0:WEIGHT_DEPTH-1];
            reg [WORD_W-1:0] q;
            always @(posedge clk) begin
                if(wr_en && (wr_bank == f)) begin
                    mem[wr_addr] <= wr_data;
                end
                if(rd_en) begin
                    q <= mem[rd_addr];
                end
            end
            assign rd_data[f*WORD_W +: WORD_W] = q;
        end
    endgenerate

endmodule
