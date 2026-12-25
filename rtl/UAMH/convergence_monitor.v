//==============================================================================
// Module: convergence_monitor.v
// Project: Bayesian CNN (BayesCNN) Hardware Accelerator
// Stage: UAMH Innovation 2 - Closed-Loop Early-Exit Sample Throttling
//------------------------------------------------------------------------------
// Purpose:
//   Watches how much the running per-channel variance changes from one Monte
//   Carlo pass to the next and signals when the predictive uncertainty has
//   stabilised, so the remaining passes can be skipped.
//
// Architectural Inputs:
//   - clk, rst_n        : Clock (220 MHz) and active-low reset.
//   - clear             : Inference start; forgets the previous pass.
//   - sample_valid      : Running statistics of pass sample_idx are valid.
//   - sample_idx        : Monte Carlo pass s these statistics include.
//   - current_variance  : Running variance vector after pass s (PF x PV channels).
//   - early_exit_en     : 1 = monitor active, 0 = never trigger.
//   - early_exit_thresh : Stability tolerance epsilon.
//   - min_samples       : Warm-up S_min; no exit is considered before pass S_min.
//
// Architectural Outputs:
//   - decision_valid    : 1-cycle pulse, LEVELS+2 cycles after sample_valid
//                         (LEVELS = log2 of the channel count): the decision for
//                         that pass is ready.
//   - early_exit_trigger: Pulses together with decision_valid when the last
//                         CONV_STABILITY_COUNT passes were all stable.
//   - variance_delta_out: max_f |var_s[f] - var_(s-1)[f]| of the last pass
//                         (saturated to EARLY_EXIT_THRESH_WIDTH bits).
//
// Description:
//   delta_s = max over channels of |var_s[f] - var_(s-1)[f]|. A pass is stable
//   when s >= min_samples and delta_s <= epsilon; the first pass after clear has
//   no predecessor and is never stable. stable_count counts consecutive stable
//   passes and resets on any unstable one; the trigger fires on the pass that
//   makes it reach CONV_STABILITY_COUNT.
//   Pipeline (one register per step, so no path holds more than one compare and
//   one subtraction): absolute differences -> LEVELS rounds of pairwise maximum
//   (16 -> 8 -> 4 -> 2 -> 1 for 16 channels) -> comparison with epsilon and
//   stable_count update. The threshold must stay constant during the check;
//   output_reducer waits for decision_valid before it goes on.
//==============================================================================

`include "bcnn_pkg.vh"

module convergence_monitor #(
    parameter PF = `PF,
    parameter PV = `PV,
    parameter SAMPLE_CNT_WIDTH = `SAMPLE_CNT_WIDTH,
    parameter VAR_OUT_WIDTH = 2*`DATA_WIDTH,
    parameter EARLY_EXIT_THRESH_WIDTH = `EARLY_EXIT_THRESH_WIDTH,
    parameter CONV_STABILITY_COUNT = `CONV_STABILITY_COUNT
)(
    input wire clk, rst_n, clear,

    input wire sample_valid,
    input wire [SAMPLE_CNT_WIDTH-1:0] sample_idx,
    input wire [(PF*PV*VAR_OUT_WIDTH)-1:0] current_variance,

    input wire early_exit_en,
    input wire [EARLY_EXIT_THRESH_WIDTH-1:0] early_exit_thresh,
    input wire [SAMPLE_CNT_WIDTH-1:0] min_samples,

    output reg decision_valid,
    output reg early_exit_trigger,
    output reg [EARLY_EXIT_THRESH_WIDTH-1:0] variance_delta_out
);

    localparam STAB_WIDTH = $clog2(CONV_STABILITY_COUNT+1);
    localparam NCH = PF*PV;
    localparam LEVELS = $clog2(NCH);
    localparam P2 = 1 << LEVELS;               // channels rounded up to a power of two

    reg [(NCH*VAR_OUT_WIDTH)-1:0] prev_variance;
    reg has_prev;
    reg [STAB_WIDTH-1:0] stable_count;

    // valid_sr[k]: tree level k holds the values of a pass (level 0 = differences)
    reg [LEVELS:0] valid_sr;
    reg had_prev_r;                            // the pass being checked has a predecessor
    reg eligible_r;                            // ... and may count as stable (enabled, s >= S_min)

    // Heap-ordered registered max tree: leaves P2-1..2*P2-2, root 0
    reg [VAR_OUT_WIDTH-1:0] node [0:2*P2-2];

    genvar i;
    generate
        // Step 1: per-channel absolute change against the previous pass
        for(i=0; i<P2; i=i+1) begin : GEN_DIFF
            if(i < NCH) begin : G_CH
                wire [VAR_OUT_WIDTH-1:0] cur_v = current_variance[i*VAR_OUT_WIDTH +: VAR_OUT_WIDTH];
                wire [VAR_OUT_WIDTH-1:0] prev_v = prev_variance[i*VAR_OUT_WIDTH +: VAR_OUT_WIDTH];
                always @(posedge clk) begin
                    node[P2-1+i] <= (cur_v > prev_v) ? (cur_v - prev_v) : (prev_v - cur_v);
                end
            end else begin : G_PAD
                always @(posedge clk) begin
                    node[P2-1+i] <= {VAR_OUT_WIDTH{1'b0}};
                end
            end
        end
        // Step 2: LEVELS rounds of pairwise maximum
        for(i=0; i<P2-1; i=i+1) begin : GEN_MAX
            always @(posedge clk) begin
                node[i] <= (node[2*i+1] > node[2*i+2]) ? node[2*i+1] : node[2*i+2];
            end
        end
    endgenerate

    // Step 3: compare the largest change with epsilon and count stable passes
    wire [VAR_OUT_WIDTH-1:0] max_delta = node[0];
    wire [EARLY_EXIT_THRESH_WIDTH-1:0] delta_sat = (max_delta > {EARLY_EXIT_THRESH_WIDTH{1'b1}}) ? {EARLY_EXIT_THRESH_WIDTH{1'b1}} : max_delta;
    wire stable = eligible_r && (max_delta <= early_exit_thresh);

    integer k;
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            prev_variance <= {(NCH*VAR_OUT_WIDTH){1'b0}};
            has_prev <= 1'b0;
            had_prev_r <= 1'b0;
            eligible_r <= 1'b0;
            valid_sr <= {(LEVELS+1){1'b0}};
            stable_count <= {STAB_WIDTH{1'b0}};
            decision_valid <= 1'b0;
            early_exit_trigger <= 1'b0;
            variance_delta_out <= {EARLY_EXIT_THRESH_WIDTH{1'b0}};
        end else if(clear) begin
            // Also drops a check that is still in the pipeline
            has_prev <= 1'b0;
            valid_sr <= {(LEVELS+1){1'b0}};
            stable_count <= {STAB_WIDTH{1'b0}};
            decision_valid <= 1'b0;
            early_exit_trigger <= 1'b0;
            variance_delta_out <= {EARLY_EXIT_THRESH_WIDTH{1'b0}};
        end else begin
            valid_sr[0] <= sample_valid;
            for(k=1; k<=LEVELS; k=k+1) begin
                valid_sr[k] <= valid_sr[k-1];
            end
            if(sample_valid) begin
                prev_variance <= current_variance;
                has_prev <= 1'b1;
                had_prev_r <= has_prev;
                eligible_r <= early_exit_en && has_prev && (sample_idx >= min_samples);
            end

            decision_valid <= valid_sr[LEVELS];
            early_exit_trigger <= 1'b0;
            if(valid_sr[LEVELS]) begin
                variance_delta_out <= had_prev_r ? delta_sat : {EARLY_EXIT_THRESH_WIDTH{1'b0}};
                if(stable) begin
                    if(stable_count != CONV_STABILITY_COUNT) begin
                        stable_count <= stable_count + 1'b1;
                    end
                    early_exit_trigger <= (stable_count >= CONV_STABILITY_COUNT-1);
                end else begin
                    stable_count <= {STAB_WIDTH{1'b0}};
                end
            end
        end
    end

endmodule
