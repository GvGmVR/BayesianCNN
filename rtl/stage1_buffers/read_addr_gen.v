//==============================================================================
// Module: read_addr_gen.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: 1 - Sliding Window Read Address Generation (data + weights)
//------------------------------------------------------------------------------
// Purpose:
//   Nested-counter FSM implementing Algorithm 1 of Fan et al. for 2D layers
//   with filter tiling, stride and per-side zero padding (D1, D2). It issues
//   one read per cycle to the data banks and, in the same cycle, the matching
//   weight-memory word.
//
// Architectural Inputs:
//   - start_layer                 : 1-cycle strobe.
//   - H_in, W_in, C_tiles         : input map stored in the bank (this strip).
//   - H_out, W_out, F_tiles       : convolution output size and filter tiles.
//   - KH, KW (1..15), stride (1..7), pad_top, pad_left.
//   - w_base                      : first weight word of this layer.
//
// Architectural Outputs (all describe the same read, registered):
//   - read_addr, re_b             : data bank row and read strobe.
//   - pad                         : the tap lies outside the input map; the
//                                   read slot is used but the data is zeroed.
//   - w_addr                      : weight word = w_base + f_tile*steps + step,
//                                   step = (kh*KW + kw)*C_tiles + c_tile.
//   - f_tile                      : filter tile of this read (selects the
//                                   per-filter scale/bias row downstream).
//   - window_done                 : last read of one output pixel.
//   - last_window                 : read belongs to the last output pixel.
//   - layer_done                  : last read of the layer.
//
// Description:
//   Loop order, outermost first: f_tile, h_out, w_out, kh, kw, c_tile.
//   For each filter tile the whole window walk is repeated over the same
//   input bank with that tile's weights (no re-ingress), so outputs leave in
//   (f_tile, h_out, w_out) order, PF filters per beat.
//   Tap position: h_in = h_out*stride + kh - pad_top,
//                 w_in = w_out*stride + kw - pad_left.
//   Bank address map (same as data_ingress_engine):
//                 addr = (c_tile*H_in + h_in)*W_in + w_in.
//   Bottom / right padding follow from the range check h_in < H_in,
//   w_in < W_in, so only pad_top / pad_left are needed here. A row strip is a
//   layer with its own H_in, pad_top and H_out. PV = 1 (one pixel per beat).
//==============================================================================

`include "bcnn_pkg.vh"

module read_addr_gen #(
    parameter ADDR_WIDTH       = `ADDR_WIDTH,
    parameter DIM_WIDTH        = `DIM_WIDTH,
    parameter TILE_CNT_WIDTH   = `TILE_CNT_WIDTH,
    parameter KERNEL_DIM_WIDTH = `KERNEL_DIM_WIDTH,
    parameter STRIDE_WIDTH     = `STRIDE_WIDTH,
    parameter PAD_WIDTH        = `PAD_WIDTH,
    parameter WADDR_WIDTH      = `WEIGHT_ADDR_WIDTH
)(
    input wire clk, rst_n, start_layer,
    input wire stall,                          // 1 = issue no read this cycle, keep the position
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
    output reg [ADDR_WIDTH-1:0] read_addr,
    output reg re_b,
    output reg pad,
    output reg [WADDR_WIDTH-1:0] w_addr,
    output reg [TILE_CNT_WIDTH-1:0] f_tile,
    output reg window_done,
    output reg last_window,
    output reg layer_done
);

    localparam STATE_IDLE = 2'b00;
    localparam STATE_READ = 2'b01;
    localparam STATE_DONE = 2'b10;

    // Signed tap coordinates need room for -pad and for h_out*stride + kh
    localparam SW = DIM_WIDTH + STRIDE_WIDTH + 2;

    reg [1:0] state;

    reg [TILE_CNT_WIDTH-1:0] ft_cnt;
    reg [DIM_WIDTH-1:0] ho_cnt, wo_cnt;
    reg [KERNEL_DIM_WIDTH-1:0] kh_cnt, kw_cnt;
    reg [TILE_CNT_WIDTH-1:0] c_cnt;

    // Weight addressing: tile base + step inside the window
    reg [WADDR_WIDTH-1:0] tile_wbase;
    reg [WADDR_WIDTH-1:0] step_cnt;
    wire [WADDR_WIDTH-1:0] steps_per_tile = KH * KW * C_tiles;

    // Tap position (signed)
    wire signed [SW-1:0] h_in = $signed({1'b0, ho_cnt}) * $signed({1'b0, stride}) + $signed({1'b0, kh_cnt}) - $signed({1'b0, pad_top});
    wire signed [SW-1:0] w_in = $signed({1'b0, wo_cnt}) * $signed({1'b0, stride}) + $signed({1'b0, kw_cnt}) - $signed({1'b0, pad_left});
    wire tap_pad = (h_in < 0) || (w_in < 0) ||
                   (h_in >= $signed({1'b0, H_in})) || (w_in >= $signed({1'b0, W_in}));
    wire [ADDR_WIDTH-1:0] tap_addr = ((c_cnt * H_in) + h_in[DIM_WIDTH-1:0]) * W_in + w_in[DIM_WIDTH-1:0];

    wire last_c  = (c_cnt  == C_tiles - 1'b1);
    wire last_kw = (kw_cnt == KW - 1'b1);
    wire last_kh = (kh_cnt == KH - 1'b1);
    wire last_wo = (wo_cnt == W_out - 1'b1);
    wire last_ho = (ho_cnt == H_out - 1'b1);
    wire last_ft = (ft_cnt == F_tiles - 1'b1);
    wire win_end = last_c && last_kw && last_kh;

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state <= STATE_IDLE;
            ft_cnt <= {TILE_CNT_WIDTH{1'b0}};
            ho_cnt <= {DIM_WIDTH{1'b0}};
            wo_cnt <= {DIM_WIDTH{1'b0}};
            kh_cnt <= {KERNEL_DIM_WIDTH{1'b0}};
            kw_cnt <= {KERNEL_DIM_WIDTH{1'b0}};
            c_cnt <= {TILE_CNT_WIDTH{1'b0}};
            tile_wbase <= {WADDR_WIDTH{1'b0}};
            step_cnt <= {WADDR_WIDTH{1'b0}};
            read_addr <= {ADDR_WIDTH{1'b0}};
            re_b <= 1'b0;
            pad <= 1'b0;
            w_addr <= {WADDR_WIDTH{1'b0}};
            f_tile <= {TILE_CNT_WIDTH{1'b0}};
            window_done <= 1'b0;
            last_window <= 1'b0;
            layer_done <= 1'b0;
        end else begin
            case(state)
                STATE_IDLE: begin
                    re_b <= 1'b0;
                    pad <= 1'b0;
                    window_done <= 1'b0;
                    last_window <= 1'b0;
                    layer_done <= 1'b0;
                    if(start_layer) begin
                        ft_cnt <= {TILE_CNT_WIDTH{1'b0}};
                        ho_cnt <= {DIM_WIDTH{1'b0}};
                        wo_cnt <= {DIM_WIDTH{1'b0}};
                        kh_cnt <= {KERNEL_DIM_WIDTH{1'b0}};
                        kw_cnt <= {KERNEL_DIM_WIDTH{1'b0}};
                        c_cnt <= {TILE_CNT_WIDTH{1'b0}};
                        tile_wbase <= w_base;
                        step_cnt <= {WADDR_WIDTH{1'b0}};
                        state <= STATE_READ;
                    end
                end
                STATE_READ: if(stall) begin
                    // Output buffer nearly full: pause, reads already issued finish
                    re_b <= 1'b0;
                    pad <= 1'b0;
                    window_done <= 1'b0;
                    last_window <= 1'b0;
                    layer_done <= 1'b0;
                end else begin
                    // One read per cycle; every output flag belongs to this read
                    re_b <= 1'b1;
                    pad <= tap_pad;
                    read_addr <= tap_pad ? {ADDR_WIDTH{1'b0}} : tap_addr;
                    w_addr <= tile_wbase + step_cnt;
                    f_tile <= ft_cnt;
                    window_done <= win_end;
                    last_window <= last_wo && last_ho && last_ft;
                    layer_done <= win_end && last_wo && last_ho && last_ft;

                    // Window walk: c_tile innermost, then kw, then kh
                    if(win_end) begin
                        c_cnt <= {TILE_CNT_WIDTH{1'b0}};
                        kw_cnt <= {KERNEL_DIM_WIDTH{1'b0}};
                        kh_cnt <= {KERNEL_DIM_WIDTH{1'b0}};
                        step_cnt <= {WADDR_WIDTH{1'b0}};
                        // Output pixel walk: w_out, h_out, then filter tile
                        if(last_wo) begin
                            wo_cnt <= {DIM_WIDTH{1'b0}};
                            if(last_ho) begin
                                ho_cnt <= {DIM_WIDTH{1'b0}};
                                if(last_ft) begin
                                    ft_cnt <= {TILE_CNT_WIDTH{1'b0}};
                                    state <= STATE_DONE;
                                end else begin
                                    ft_cnt <= ft_cnt + 1'b1;
                                    tile_wbase <= tile_wbase + steps_per_tile;
                                end
                            end else begin
                                ho_cnt <= ho_cnt + 1'b1;
                            end
                        end else begin
                            wo_cnt <= wo_cnt + 1'b1;
                        end
                    end else begin
                        step_cnt <= step_cnt + 1'b1;
                        if(last_c) begin
                            c_cnt <= {TILE_CNT_WIDTH{1'b0}};
                            if(last_kw) begin
                                kw_cnt <= {KERNEL_DIM_WIDTH{1'b0}};
                                kh_cnt <= kh_cnt + 1'b1;
                            end else begin
                                kw_cnt <= kw_cnt + 1'b1;
                            end
                        end else begin
                            c_cnt <= c_cnt + 1'b1;
                        end
                    end
                end
                STATE_DONE: begin
                    re_b <= 1'b0;
                    pad <= 1'b0;
                    window_done <= 1'b0;
                    last_window <= 1'b0;
                    layer_done <= 1'b0;
                    state <= STATE_IDLE;
                end
                default: begin
                    state <= STATE_IDLE;
                end
            endcase
        end
    end

endmodule
