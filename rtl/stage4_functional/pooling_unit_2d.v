//==============================================================================
// Module: pooling_unit_2d.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: 4 - 2D Spatial Dimension Downsampling (line-buffer 2x2 pooling)
//------------------------------------------------------------------------------
// Purpose:
//   True 2x2 stride-2 Max or Average pooling on a raster stream of pixels,
//   for any even map width up to MAX_POOL_W (D8).
//
// Architectural Inputs:
//   - clk, rst_n        : Clock (220 MHz) and active-low reset.
//   - layer_start       : Restart the row / column position (start of a layer).
//   - valid_in          : One pixel (PF x PV channels) of the raster stream.
//   - pool_mode         : 2-bit mode (00=Bypass, 01=Max Pool, 10=Avg Pool).
//   - pool_width        : Width of the incoming (convolution output) rows.
//   - features_in       : PF x PV parallel 8-bit channels.
//
// Architectural Outputs:
//   - pooled_features   : One pooled pixel.
//   - valid_out         : Strobe, one per 2x2 window (every input in Bypass).
//
// Description:
//   Pixels arrive row by row, w fastest. A horizontal pair (columns 2j, 2j+1)
//   is reduced first: max of the two, or their sum. On even rows the pair
//   result goes into a line buffer of pool_width/2 entries; on odd rows it is
//   combined with the stored entry and the window result is emitted, so the
//   output is again a raster stream ((H/2) x (W/2)). Average = floor(sum/4)
//   (arithmetic shift), as before. The row parity simply continues across
//   filter tiles because every tile has an even number of rows (H_out even,
//   also for row strips). Latency: one register, as the old unit.
//   Line buffer: MAX_POOL_W/2 entries x PF x PV x (DATA_WIDTH+1) bits,
//   asynchronous read (distributed RAM).
//==============================================================================

`include "bcnn_pkg.vh"

module pooling_unit_2d #(
    parameter DATA_WIDTH = `DATA_WIDTH,
    parameter PF = `PF,
    parameter PV = `PV,
    parameter POOL_MODE_WIDTH = `POOL_MODE_WIDTH,
    parameter DIM_WIDTH = `DIM_WIDTH,
    parameter MAX_POOL_W = `MAX_POOL_W
)(
    input wire clk, rst_n, valid_in,
    input wire layer_start,
    input wire [POOL_MODE_WIDTH-1:0] pool_mode,
    input wire [DIM_WIDTH-1:0] pool_width,
    input wire [(PF*PV*DATA_WIDTH)-1:0] features_in,
    output reg [(PF*PV*DATA_WIDTH)-1:0] pooled_features,
    output reg valid_out
);

    localparam NL = PF*PV;
    localparam EW = DATA_WIDTH + 1;              // pair sum width
    localparam LB_DEPTH = (MAX_POOL_W/2 > 0) ? MAX_POOL_W/2 : 1;
    localparam LB_AW = (LB_DEPTH > 1) ? $clog2(LB_DEPTH) : 1;

    reg [DIM_WIDTH-1:0] col;
    reg odd_row;
    wire odd_col = col[0];
    wire [LB_AW-1:0] lb_idx = col[LB_AW:1];      // col / 2

    reg [(NL*DATA_WIDTH)-1:0] hold;              // pixel at the even column
    reg [(NL*EW)-1:0] line_buf [0:LB_DEPTH-1];
    wire [(NL*EW)-1:0] lb_rd = line_buf[lb_idx];

    wire is_max = (pool_mode == `POOL_MODE_MAX);
    wire is_avg = (pool_mode == `POOL_MODE_AVG);

    // Horizontal pair result and full window result per lane
    reg [(NL*EW)-1:0] pair_val;
    reg [(NL*DATA_WIDTH)-1:0] win_val;
    integer i;
    reg signed [DATA_WIDTH-1:0] a, b;
    reg signed [EW-1:0] p, q;
    reg signed [EW:0] s4;
    always @(*) begin
        for(i=0; i<NL; i=i+1) begin
            a = hold[i*DATA_WIDTH +: DATA_WIDTH];
            b = features_in[i*DATA_WIDTH +: DATA_WIDTH];
            if(is_max) p = (b > a) ? b : a;
            else p = a + b;
            pair_val[i*EW +: EW] = p;
            q = lb_rd[i*EW +: EW];
            if(is_max) begin
                win_val[i*DATA_WIDTH +: DATA_WIDTH] = (p > q) ? p[DATA_WIDTH-1:0] : q[DATA_WIDTH-1:0];
            end else begin
                s4 = p + q;
                win_val[i*DATA_WIDTH +: DATA_WIDTH] = s4 >>> 2;
            end
        end
    end

    always @(posedge clk) begin
        if(valid_in && (is_max || is_avg) && odd_col && !odd_row) begin
            line_buf[lb_idx] <= pair_val;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            col <= {DIM_WIDTH{1'b0}};
            odd_row <= 1'b0;
            hold <= {(NL*DATA_WIDTH){1'b0}};
            pooled_features <= {(NL*DATA_WIDTH){1'b0}};
            valid_out <= 1'b0;
        end else if(layer_start) begin
            col <= {DIM_WIDTH{1'b0}};
            odd_row <= 1'b0;
            valid_out <= 1'b0;
        end else if(valid_in) begin
            if(is_max || is_avg) begin
                if(col == pool_width - 1'b1) begin
                    col <= {DIM_WIDTH{1'b0}};
                    odd_row <= ~odd_row;
                end else begin
                    col <= col + 1'b1;
                end
                if(!odd_col) begin
                    hold <= features_in;
                end
                if(odd_col && odd_row) begin
                    pooled_features <= win_val;
                end
                valid_out <= odd_col && odd_row;
            end else begin
                pooled_features <= features_in;
                valid_out <= 1'b1;
            end
        end else begin
            valid_out <= 1'b0;
        end
    end

endmodule
