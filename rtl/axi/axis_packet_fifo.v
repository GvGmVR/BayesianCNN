//==============================================================================
// Module: axis_packet_fifo.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: AXI wrapper - Output Stream Buffer
//------------------------------------------------------------------------------
// Purpose:
//   Turns the accelerator's "valid only" output beats into an AXI4-Stream with
//   back-pressure and an end-of-packet marker, so an AXI DMA can receive them.
//
// Architectural Inputs:
//   - clk, rst_n, clear : Clock, active-low reset, and a strobe that empties
//                         the buffer and the overflow flag.
//   - in_valid, in_data : One beat per cycle at most; cannot be refused.
//   - in_last           : Strobe after the last beat of a packet (layer_done).
//   - m_tready          : AXI4-Stream ready.
//
// Architectural Outputs:
//   - m_tvalid, m_tdata, m_tlast : AXI4-Stream master.
//   - almost_full       : Fewer than MARGIN free places; the source must stop.
//   - overflow          : Sticky, a beat was lost (cannot happen while the
//                         source respects almost_full).
//
// Description:
//   in_last comes some cycles after the last beat, so the newest beat waits in
//   a holding register. It goes into the FIFO without the marker when another
//   beat follows, and with the marker when in_last arrives. A packet with no
//   beats produces nothing. The FIFO is a block RAM with a registered read.
//==============================================================================

module axis_packet_fifo #(
    parameter WIDTH = 128,
    parameter DEPTH = 512,                     // power of two
    parameter MARGIN = 32
)(
    input wire clk, rst_n, clear,

    input wire in_valid,
    input wire [WIDTH-1:0] in_data,
    input wire in_last,
    output wire almost_full,
    output reg overflow,

    output reg m_tvalid,
    output wire [WIDTH-1:0] m_tdata,
    output wire m_tlast,
    input wire m_tready
);

    localparam AW = $clog2(DEPTH);

    // Holding register for the newest beat
    reg held;
    reg [WIDTH-1:0] held_data;
    wire push = held && (in_valid || in_last);

    (* ram_style = "block" *) reg [WIDTH:0] mem [0:DEPTH-1];
    reg [WIDTH:0] rd_word;
    reg [AW-1:0] wr_ptr, rd_ptr;
    reg [AW:0] count;

    wire full = (count == DEPTH);
    wire do_push = push && !full;
    wire do_pop = (count != 0) && (!m_tvalid || m_tready);

    assign almost_full = (count >= DEPTH - MARGIN);
    assign m_tdata = rd_word[WIDTH-1:0];
    assign m_tlast = rd_word[WIDTH];

    always @(posedge clk) begin
        if(in_valid) begin
            held_data <= in_data;
        end
        if(do_push) begin
            mem[wr_ptr] <= {in_last && !in_valid, held_data};
        end
        if(do_pop) begin
            rd_word <= mem[rd_ptr];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            held <= 1'b0;
            wr_ptr <= {AW{1'b0}};
            rd_ptr <= {AW{1'b0}};
            count <= {(AW+1){1'b0}};
            m_tvalid <= 1'b0;
            overflow <= 1'b0;
        end else if(clear) begin
            held <= 1'b0;
            wr_ptr <= {AW{1'b0}};
            rd_ptr <= {AW{1'b0}};
            count <= {(AW+1){1'b0}};
            m_tvalid <= 1'b0;
            overflow <= 1'b0;
        end else begin
            if(in_valid) begin
                held <= 1'b1;
            end else if(in_last) begin
                held <= 1'b0;
            end
            if(push && full) begin
                overflow <= 1'b1;
            end
            if(do_push) begin
                wr_ptr <= wr_ptr + 1'b1;
            end
            if(do_pop) begin
                rd_ptr <= rd_ptr + 1'b1;
                m_tvalid <= 1'b1;
            end else if(m_tready) begin
                m_tvalid <= 1'b0;
            end
            count <= count + (do_push ? 1'b1 : 1'b0) - (do_pop ? 1'b1 : 1'b0);
        end
    end

endmodule
