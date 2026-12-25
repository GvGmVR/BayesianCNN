`timescale 1ns / 1ps
//==============================================================================
// Testbench: tb_convergence_monitor.v
// The pipelined convergence_monitor against a behavioural model of the original
// single-cycle check (same decision, same delta, only later):
//   random variance vectors that drift, jump or stay equal, with random
//   thresholds, warm-ups and enables, for 16, 5 and 1 channels, and a clear
//   that arrives while a check is still in the pipeline.
// Checks for every pass: early_exit_trigger, variance_delta_out, and that
// decision_valid comes exactly log2(channels) + 2 cycles after sample_valid.
//==============================================================================
`include "bcnn_pkg.vh"

module monitor_check #(
    parameter NCH = 16,
    parameter SEED = 1
)(
    input wire clk,
    output reg finished,
    output integer errors,
    output integer passes,
    output integer triggers
);
    localparam VW = 16;
    localparam SW = `SAMPLE_CNT_WIDTH;
    localparam LAT = $clog2(NCH) + 2;

    reg rst_n, clear, sample_valid, en;
    reg [SW-1:0] idx, min_s;
    reg [15:0] thresh;
    reg [(NCH*VW)-1:0] cur;
    wire decision_valid, trig;
    wire [15:0] delta;

    convergence_monitor #(.PF(NCH), .PV(1)) dut (
        .clk(clk), .rst_n(rst_n), .clear(clear), .sample_valid(sample_valid), .sample_idx(idx),
        .current_variance(cur), .early_exit_en(en), .early_exit_thresh(thresh), .min_samples(min_s),
        .decision_valid(decision_valid), .early_exit_trigger(trig), .variance_delta_out(delta)
    );

    integer seed, run, s, f, i, d, maxd, lat, step, m_count, jump;
    integer prev [0:NCH-1];
    integer now [0:NCH-1];
    reg m_has, m_stable, m_trig;

    task do_clear;
        begin
            @(negedge clk); clear = 1;
            @(negedge clk); clear = 0;
            m_has = 0; m_count = 0;
        end
    endtask

    initial begin
        finished = 0; errors = 0; passes = 0; triggers = 0; seed = SEED;
        rst_n = 0; clear = 0; sample_valid = 0; en = 0; idx = 0; min_s = 0; thresh = 0; cur = 0;
        repeat(3) @(negedge clk);
        rst_n = 1;
        for(run=0; run<200; run=run+1) begin
            do_clear;
            en = ({$random(seed)} % 8) != 0;
            min_s = 2 + {$random(seed)} % 4;
            thresh = (run % 10 == 0) ? 16'd0 : (run % 10 == 1) ? 16'hFFFF : {$random(seed)} % 400;
            for(f=0; f<NCH; f=f+1) now[f] = {$random(seed)} % 65536;
            for(s=1; s<=12; s=s+1) begin
                step = {$random(seed)} % 3;
                jump = ({$random(seed)} % 6) == 0;
                for(f=0; f<NCH; f=f+1) begin
                    prev[f] = now[f];
                    if(jump) now[f] = {$random(seed)} % 65536;
                    else if(step != 0) now[f] = now[f] + ({$random(seed)} % 400) - 200;
                    if(now[f] < 0) now[f] = 0;
                    if(now[f] > 65535) now[f] = 65535;
                    cur[f*VW +: VW] = now[f];
                end
                // Model: the original combinational loop
                maxd = 0;
                for(f=0; f<NCH; f=f+1) begin
                    d = (now[f] > prev[f]) ? now[f] - prev[f] : prev[f] - now[f];
                    if(d > maxd) maxd = d;
                end
                m_stable = en && m_has && (s >= min_s) && (maxd <= thresh);
                m_trig = m_stable && (m_count >= `CONV_STABILITY_COUNT-1);
                m_count = m_stable ? m_count + 1 : 0;

                @(negedge clk); sample_valid = 1; idx = s;
                @(negedge clk); sample_valid = 0;
                lat = 1;
                while(!decision_valid && lat < 40) begin
                    if(trig) begin errors = errors + 1; $display("[ERROR] trigger without decision_valid"); end
                    @(negedge clk);
                    lat = lat + 1;
                end
                passes = passes + 1;
                if(m_trig) triggers = triggers + 1;
                if(lat != LAT || trig !== m_trig || delta !== (m_has ? maxd : 0)) begin
                    errors = errors + 1;
                    $display("[ERROR] %0d channels run %0d pass %0d: latency %0d (%0d) trigger %b (%b) delta %0d (%0d)",
                             NCH, run, s, lat, LAT, trig, m_trig, delta, m_has ? maxd : 0);
                end
                m_has = 1;
            end
            // clear while a check is in the pipeline: its decision must not appear
            @(negedge clk); sample_valid = 1;
            @(negedge clk); sample_valid = 0;
            do_clear;
            for(i=0; i<LAT+2; i=i+1) begin
                if(decision_valid || trig) begin
                    errors = errors + 1;
                    $display("[ERROR] %0d channels: decision survived clear", NCH);
                end
                @(negedge clk);
            end
        end
        finished = 1;
    end
endmodule

module tb_convergence_monitor;
    reg clk = 0;
    always #5 clk = ~clk;

    wire f0, f1, f2;
    wire [31:0] e0, e1, e2, p0, p1, p2, t0, t1, t2;
    monitor_check #(.NCH(16), .SEED(11)) u16 (.clk(clk), .finished(f0), .errors(e0), .passes(p0), .triggers(t0));
    monitor_check #(.NCH(5), .SEED(22)) u5 (.clk(clk), .finished(f1), .errors(e1), .passes(p1), .triggers(t1));
    monitor_check #(.NCH(1), .SEED(33)) u1 (.clk(clk), .finished(f2), .errors(e2), .passes(p2), .triggers(t2));

    initial begin
        #5000000;
        $display("[ERROR] Timeout");
        $finish;
    end

    initial begin
        wait(f0 && f1 && f2);
        $display("[INFO] passes checked %0d / %0d / %0d, early exits %0d / %0d / %0d (16 / 5 / 1 channels)",
                 p0, p1, p2, t0, t1, t2);
        if(t0 == 0 || t1 == 0 || t2 == 0) $display("[ERROR] a channel count never triggered an early exit");
        else if(e0 + e1 + e2 == 0) $display("   ALL TESTS PASSED (0 ERRORS)");
        else $display("   TESTBENCH COMPLETED WITH %0d ERRORS.", e0 + e1 + e2);
        $finish;
    end
endmodule
