//==============================================================================
// Module: data_ingress_engine.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: 1 - Data Ingress & Write Marshalling
//------------------------------------------------------------------------------
// Purpose:
//   DMA write engine that receives a flat stream of PC-channel beats and
//   writes them into the on-chip bank array with the mapping function
//   M(c_tile, h, w) shared with the read address generator.
//
// Architectural Inputs:
//   - start_ingress            : 1-cycle strobe.
//   - H, W, C_tiles            : geometry of the map being loaded (one strip).
//   - dram_valid, dram_data_in : PC x DATA_WIDTH beat stream (valid/ready).
//
// Architectural Outputs:
//   - dram_ready, ingress_busy, ingress_done.
//   - we_a, addr_a, din_a      : bank write bus (all PV x PC banks, one row).
//
// Description:
//   Write order is c_tile OUTERMOST, then h, then w (L5):
//       addr = (c_tile*H + h)*W + w
//   A layer's egress leaves in (f_tile, h_out, w_out) order with PF = PC
//   filters per beat, so it can be streamed straight back in as the next
//   layer's input. Because the order matches the map, the address is simply
//   the beat count; the coordinate counters are kept for clarity and for
//   ingress_done. PV = 1: each beat goes to every PV bank group.
//==============================================================================

`include "bcnn_pkg.vh"

module data_ingress_engine #(
    parameter DATA_WIDTH       = `DATA_WIDTH,
    parameter ADDR_WIDTH       = `ADDR_WIDTH,
    parameter DIM_WIDTH        = `DIM_WIDTH,
    parameter TILE_CNT_WIDTH   = `TILE_CNT_WIDTH,
    parameter PC               = `PC,
    parameter PV               = `PV
)(
    input wire clk, rst_n, start_ingress,
    output reg ingress_busy,
    output reg ingress_done,

    input wire [DIM_WIDTH-1:0] H,
    input wire [DIM_WIDTH-1:0] W,
    input wire [TILE_CNT_WIDTH-1:0] C_tiles,

    // AXI-stream style beat input
    input wire dram_valid,
    output reg dram_ready,
    input wire [(PC*DATA_WIDTH)-1:0] dram_data_in,

    output reg [(PV*PC)-1:0] we_a,
    output reg [ADDR_WIDTH-1:0] addr_a,
    output reg [(PV*PC*DATA_WIDTH)-1:0] din_a
);

    localparam STATE_IDLE  = 2'b00;
    localparam STATE_WRITE = 2'b01;
    localparam STATE_DONE  = 2'b10;

    reg [1:0] state;

    reg [TILE_CNT_WIDTH-1:0] c_cnt;
    reg [DIM_WIDTH-1:0] h_cnt, w_cnt;
    reg [ADDR_WIDTH-1:0] beat_addr; // = (c_cnt*H + h_cnt)*W + w_cnt

    wire last_w = (w_cnt == W - 1'b1);
    wire last_h = (h_cnt == H - 1'b1);
    wire last_c = (c_cnt == C_tiles - 1'b1);

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state <= STATE_IDLE;
            ingress_busy <= 1'b0;
            ingress_done <= 1'b0;
            dram_ready <= 1'b0;
            we_a <= {(PV*PC){1'b0}};
            addr_a <= {ADDR_WIDTH{1'b0}};
            din_a <= {(PV*PC*DATA_WIDTH){1'b0}};
            c_cnt <= {TILE_CNT_WIDTH{1'b0}};
            h_cnt <= {DIM_WIDTH{1'b0}};
            w_cnt <= {DIM_WIDTH{1'b0}};
            beat_addr <= {ADDR_WIDTH{1'b0}};
        end else begin
            case(state)
                STATE_IDLE: begin
                    ingress_done <= 1'b0;
                    we_a <= {(PV*PC){1'b0}};
                    if(start_ingress) begin
                        state <= STATE_WRITE;
                        ingress_busy <= 1'b1;
                        dram_ready <= 1'b1;
                        c_cnt <= {TILE_CNT_WIDTH{1'b0}};
                        h_cnt <= {DIM_WIDTH{1'b0}};
                        w_cnt <= {DIM_WIDTH{1'b0}};
                        beat_addr <= {ADDR_WIDTH{1'b0}};
                    end
                end
                STATE_WRITE: begin
                    if(dram_valid && dram_ready) begin
                        addr_a <= beat_addr;
                        we_a <= {(PV*PC){1'b1}};
                        din_a <= {PV{dram_data_in}};
                        beat_addr <= beat_addr + 1'b1;
                        if(last_w) begin
                            w_cnt <= {DIM_WIDTH{1'b0}};
                            if(last_h) begin
                                h_cnt <= {DIM_WIDTH{1'b0}};
                                if(last_c) begin
                                    c_cnt <= {TILE_CNT_WIDTH{1'b0}};
                                    state <= STATE_DONE;
                                    dram_ready <= 1'b0;
                                    ingress_busy <= 1'b0;
                                    ingress_done <= 1'b1;
                                end else begin
                                    c_cnt <= c_cnt + 1'b1;
                                end
                            end else begin
                                h_cnt <= h_cnt + 1'b1;
                            end
                        end else begin
                            w_cnt <= w_cnt + 1'b1;
                        end
                    end else begin
                        we_a <= {(PV*PC){1'b0}};
                    end
                end
                STATE_DONE: begin
                    we_a <= {(PV*PC){1'b0}};
                    ingress_done <= 1'b1;
                    state <= STATE_IDLE;
                end
                default: state <= STATE_IDLE;
            endcase
        end
    end

endmodule
