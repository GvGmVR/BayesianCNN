//==============================================================================
// Module: adder_tree.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: 3 - Fully Parameterized Log2-Level Binary Adder Tree
//------------------------------------------------------------------------------
// Purpose:
//   Sums PC parallel multiplication products into a single scalar channel dot-product.
//
// Architectural Inputs:
//   - prod_vec        : PC parallel signed products from Multiplier Array (PC x IN_WIDTH bits).
//
// Architectural Outputs:
//   - sum_out         : Signed sum of width OUT_WIDTH (default IN_WIDTH + clog2(PC)).
//
// Description:
//   Balanced binary tree with clog2(PC) levels for ANY PC (D4). The leaves are
//   padded with zeros up to the next power of two (P2). The tree is stored as a
//   heap: node i adds nodes 2i+1 and 2i+2; leaves are nodes P2-1 .. 2*P2-2 and
//   the root is node 0. Every node is OUT_WIDTH bits wide (sign-extended);
//   synthesis trims the unused upper bits of the lower levels. Combinational.
//   LOG2_PC is kept for port compatibility; the tree depth comes from PC.
//==============================================================================

`include "bcnn_pkg.vh"

// use_dsp = "no": otherwise Vivado folds the tree into the adders of the
// multiplier DSPs, one long chain of PC additions in a single cycle (14 ns)
(* use_dsp = "no" *)
module adder_tree #(
    parameter PC = `PC,
    parameter LOG2_PC = $clog2(PC),
    parameter IN_WIDTH = `MULT_OUT_WIDTH,
    parameter OUT_WIDTH = IN_WIDTH + $clog2(PC)
)(
    input wire [(PC*IN_WIDTH-1):0] prod_vec,
    output wire signed [OUT_WIDTH-1:0] sum_out
);

    localparam LEVELS = $clog2(PC);
    localparam P2 = 1 << LEVELS;          // PC rounded up to a power of two
    localparam NODES = 2*P2 - 1;

    (* use_dsp = "no" *) wire signed [OUT_WIDTH-1:0] node [0:NODES-1];

    genvar i;
    generate
        // Leaves: products (sign-extended), zero padding beyond PC
        for(i=0; i<P2; i=i+1) begin : GEN_LEAF
            if(i < PC) begin : G_PROD
                wire signed [IN_WIDTH-1:0] p = prod_vec[i*IN_WIDTH +: IN_WIDTH];
                assign node[P2-1+i] = p;
            end else begin : G_PAD
                assign node[P2-1+i] = {OUT_WIDTH{1'b0}};
            end
        end
        // Internal nodes
        for(i=0; i<P2-1; i=i+1) begin : GEN_NODE
            assign node[i] = node[2*i+1] + node[2*i+2];
        end
    endgenerate

    assign sum_out = node[0];

endmodule
