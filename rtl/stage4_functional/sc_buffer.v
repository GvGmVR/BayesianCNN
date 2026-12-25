//==============================================================================
// Module: sc_buffer.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: 4 - Shortcut (SC) buffer for ResNet skip connections
//------------------------------------------------------------------------------
// Purpose:
//   On-chip sequential memory that keeps the output of a shortcut layer
//   (sc_write) until a later layer of the same block adds it (sc_add), so the
//   skip operand never goes through DRAM (Fig. 9 SC buffer in Fan et al.).
//
// Architectural Inputs:
//   - wr_restart        : Start of an sc_write layer (write pointer to 0).
//   - wr_en, wr_data    : One output beat of that layer, in (f_tile, h, w)
//                         order.
//   - rd_restart        : Start of an sc_add layer (read pointer to 0).
//   - rd_next           : The current beat was consumed by the adder.
//
// Architectural Outputs:
//   - rd_data           : Beat at the read pointer (first-word fall-through,
//                         valid from the cycle after rd_restart).
//   - wr_count          : Beats written since wr_restart.
//   - overflow          : Sticky: a write arrived with the buffer full.
//
// Description:
//   SC_DEPTH beats of PF x PV bytes (DroNet needs 25*25*32 bytes, i.e.
//   625 x 2 beats at PF = 16). The read data register is loaded from the
//   next read address every cycle, which maps onto a BRAM with a registered
//   address. The shortcut layer and the adding layer produce their outputs
//   in the same (f_tile, h, w) order, so beat k of one is added to beat k of
//   the other.
//==============================================================================

`include "bcnn_pkg.vh"

module sc_buffer #(
    parameter DATA_WIDTH = `DATA_WIDTH,
    parameter PF = `PF,
    parameter PV = `PV,
    parameter SC_DEPTH = `SC_DEPTH,
    parameter SC_AW = $clog2(SC_DEPTH + 1)
)(
    input wire clk, rst_n,
    input wire wr_restart,
    input wire wr_en,
    input wire [(PF*PV*DATA_WIDTH)-1:0] wr_data,
    input wire rd_restart,
    input wire rd_next,
    output reg [(PF*PV*DATA_WIDTH)-1:0] rd_data,
    output reg [SC_AW-1:0] wr_count,
    output reg overflow
);

    localparam LW = PF*PV*DATA_WIDTH;

    reg [LW-1:0] mem [0:SC_DEPTH-1];
    reg [SC_AW-1:0] rd_ptr;

    wire [SC_AW-1:0] rd_ptr_next = rd_restart ? {SC_AW{1'b0}} :
                                   rd_next ? rd_ptr + 1'b1 : rd_ptr;

    always @(posedge clk) begin
        if(wr_en && !wr_restart && (wr_count < SC_DEPTH)) begin
            mem[wr_count] <= wr_data;
        end
        if(rd_ptr_next < SC_DEPTH) begin
            rd_data <= mem[rd_ptr_next];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            wr_count <= {SC_AW{1'b0}};
            rd_ptr <= {SC_AW{1'b0}};
            overflow <= 1'b0;
        end else begin
            rd_ptr <= rd_ptr_next;
            if(wr_restart) begin
                wr_count <= {SC_AW{1'b0}};
            end else if(wr_en) begin
                if(wr_count < SC_DEPTH) begin
                    wr_count <= wr_count + 1'b1;
                end else begin
                    overflow <= 1'b1;
                end
            end
        end
    end

endmodule
