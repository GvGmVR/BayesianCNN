//==============================================================================
// Module: multiplier_array.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: 3 - Parallel Channel Multipliers
//------------------------------------------------------------------------------
// Purpose:
//   Performs PC parallel signed multiplications between input features and filter weights.
//
// Architectural Inputs:
//   - clk        : Clock.
//   - data_vec   : PC parallel signed activations from Smart Data Buffer (PC x DATA_WIDTH bits).
//   - weight_vec : PC parallel signed weights from Smart Weight Buffer (PC x DATA_WIDTH bits).
//
// Architectural Outputs:
//   - prod_vec   : PC parallel signed products (PC x MULT_OUT_WIDTH bits), registered:
//                  valid one cycle after data_vec / weight_vec.
//
// Description:
//   Unrolls PC signed 8x8 multipliers. use_dsp keeps each one in a DSP block
//   (Vivado would otherwise build 8x8 products from LUTs), and the product
//   register is the DSP's own output register. It has no reset, because the DSP
//   registers have no asynchronous one; mac_unit resets the matching valid bit.
//   One multiplier per DSP; the paper's two-per-DSP packing is not done yet.
//==============================================================================

`include "bcnn_pkg.vh"

module multiplier_array #(
    parameter DATA_WIDTH = `DATA_WIDTH,
    parameter PC = `PC,
    parameter MULT_OUT_WIDTH = `MULT_OUT_WIDTH
)(
    input wire clk,
    input wire [(PC*DATA_WIDTH)-1:0] data_vec,
    input wire [(PC*DATA_WIDTH)-1:0] weight_vec,

    output wire [(PC*MULT_OUT_WIDTH)-1:0] prod_vec
);

    genvar i;
    generate
        for (i=0; i<PC;i=i+1) begin: GEN_MULT
            wire signed [DATA_WIDTH-1:0] in_elem;
            wire signed [DATA_WIDTH-1:0] w_elem;
            (* use_dsp = "yes" *) reg signed [MULT_OUT_WIDTH-1:0] prod_elem;

            assign in_elem = data_vec[(i+1)*DATA_WIDTH-1:i*DATA_WIDTH];
            assign w_elem = weight_vec[(i+1)*DATA_WIDTH-1:i*DATA_WIDTH];
            always @(posedge clk) begin
                prod_elem <= in_elem * w_elem;
            end

            assign prod_vec[(i+1)*MULT_OUT_WIDTH-1:i*MULT_OUT_WIDTH] = prod_elem;
        end
    endgenerate
endmodule
