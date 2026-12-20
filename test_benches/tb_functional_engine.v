`timescale 1ns / 1ps
`include "bcnn_pkg.vh"

module tb_functional_engine;

    reg clk;
    reg rst_n;

    reg valid_in;
    reg sc_en;
    reg [`POOL_MODE_WIDTH-1:0] pool_mode;
    reg layer_start;
    reg [`DIM_WIDTH-1:0] pool_width;
    reg mcd_en;

    // Feature Map Data Inputs
    reg [(`PF * `PV * `DATA_WIDTH)-1:0] conv_features_in;
    reg [(`PF * `PV * `DATA_WIDTH)-1:0] sc_features_in;

    // Stage 2 Sampler Signals (Integrated)
    reg sampler_en;
    reg load_seed;
    reg [`LFSR_WIDTH-1:0] seed_in;
    wire [`PF-1:0] sampler_mask_out;
    wire sampler_mask_valid;
    wire sampler_mask_empty;
    wire sampler_mask_full;
    wire [`MASK_FIFO_ADDR:0] sampler_mask_count;
    wire stage4_mask_pop;
    reg  mask_load;

    // Stage 4 Outputs
    wire [(`PF * `PV * `DATA_WIDTH)-1:0] stage4_features_out;
    wire stage4_valid_out;


    // Instantiate Stage 2 (Bernoulli Sampler)
    bernoulli_sampler #(
        .PF(`PF),
        .LFSR_WIDTH(`LFSR_WIDTH),
        .N_LFSR(`N_LFSR),
        .FIFO_DEPTH(`MASK_FIFO_DEPTH),
        .FIFO_ADDR(`MASK_FIFO_ADDR)
    ) u_sampler (
        .clk(clk),
        .rst_n(rst_n),
        .sampler_en(sampler_en),
        .load_seed(load_seed),
        .seed_in(seed_in),
        .mask_pop(stage4_mask_pop),
        .mask_out(sampler_mask_out),
        .mask_valid(sampler_mask_valid),
        .mask_empty(sampler_mask_empty),
        .mask_full(sampler_mask_full),
        .mask_count(sampler_mask_count)
    );

    // Instantiate Stage 4 (Functional Engine DUT)
    functional_engine #(
        .DATA_WIDTH(`DATA_WIDTH),
        .PC(`PC),
        .PF(`PF),
        .PV(`PV),
        .POOL_MODE_WIDTH(`POOL_MODE_WIDTH),
        .DIM_WIDTH(`DIM_WIDTH),
        .MAX_POOL_W(256)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .valid_in(valid_in),
        .sc_en(sc_en),
        .pool_mode(pool_mode),
        .layer_start(layer_start),
        .pool_width(pool_width),
        .mcd_en(mcd_en),
        .conv_features_in(conv_features_in),
        .sc_features_in(sc_features_in),
        .mask_in(sampler_mask_out),
        .mask_valid(sampler_mask_valid),
        .mask_load(mask_load),
        .mask_pop(stage4_mask_pop),
        .stage4_features_out(stage4_features_out),
        .stage4_valid_out(stage4_valid_out),
        .premask_features_out(),
        .premask_valid_out()
    );

    always #2.27 clk =~clk;

    integer f,error_count;

    reg signed [7:0] ch0_out, ch1_out;

    // Test 5 bookkeeping
    reg [`PF-1:0] applied_mask;
    reg signed [7:0] pix_val;
    integer p, t5_errors, pop_count;

    always @(posedge clk) if (stage4_mask_pop) pop_count = pop_count + 1;

    // Test 6 bookkeeping: raster pooling of a wide map against a reference model
    localparam T6_W = 100;
    localparam T6_H = 6;
    localparam NL6 = `PF * `PV;
    reg signed [7:0] t6_pix [0:T6_H*T6_W*NL6-1];
    reg signed [7:0] t6_exp [0:(T6_H/2)*(T6_W/2)*NL6-1];
    integer q6, t6_seen, t6_errors, t6_mode, r6, c6, l6, k6, sum6;
    reg signed [7:0] m6, v6;
    reg t6_on;
    always @(posedge clk) begin
        if (t6_on && stage4_valid_out) begin
            for (q6 = 0; q6 < NL6; q6 = q6 + 1) begin
                if ($signed(stage4_features_out[q6*8 +: 8]) !== t6_exp[t6_seen*NL6 + q6]) begin
                    if (t6_errors < 10)
                        $display("[ERROR] Pool out %0d lane %0d: got %0d expected %0d", t6_seen, q6,
                                 $signed(stage4_features_out[q6*8 +: 8]), t6_exp[t6_seen*NL6 + q6]);
                    t6_errors = t6_errors + 1;
                end
            end
            t6_seen = t6_seen + 1;
        end
    end

    // Watchdog Timeout
    initial begin
        #60000;
        $display("\n[ERROR] Simulation timed out!");
        $finish;
    end

    initial begin
        $dumpfile("sim/stage4/stage4_simulation.vcd");
        $dumpvars(0, tb_functional_engine);

        clk= 0;
        rst_n = 0;
        valid_in = 0;
        sc_en = 0;
        pool_mode = `POOL_MODE_BYPASS;
        layer_start = 0;
        pool_width = 2;
        mcd_en = 0;
        conv_features_in = 0;
        sc_features_in = 0;
        sampler_en = 0;
        load_seed = 0;
        mask_load = 0;
        pop_count = 0;
        t6_on = 0;
        t5_errors = 0;
        seed_in = { {(`LFSR_WIDTH-16){1'b0}}, 16'hACE1 };
        error_count = 0;

        $display("   STARTING STAGE 4 (FUNCTIONAL & DROPOUT ENGINE) TESTBENCH");


        #10
        rst_n =1;
        #10

        // TEST CASE 1: Reset State Check
        if (stage4_valid_out !== 1'b0) begin
            $display("[ERROR] Reset state invalid! stage4_valid_out should be 0.");
            error_count = error_count + 1;
        end else begin
            $display("[TEST 1 PASSED] Reset & Idle state verified.");
        end

        // TEST CASE 2: ResNet Shortcut (SC) Addition & Saturation Test
        $display("\n[TEST 2] Testing ResNet Shortcut (SC) Skip Addition & Saturation...");

        sc_en =1'b1;
        pool_mode = `POOL_MODE_BYPASS;
        mcd_en = 1'b0;

        // Channel 0: 20 + 15 = 35
        // Channel 1: 100 + 50 = 150 -> Clamped to +127 (Saturation)
        for(f=0;f<`PF;f=f+1)begin 
            if(f==0) begin 
                conv_features_in[f*8 +: 8] = 8'sd20;
                sc_features_in[f*8 +: 8]   = 8'sd15;
            end else if (f == 1) begin
                conv_features_in[f*8 +: 8] = 8'sd100;
                sc_features_in[f*8 +: 8]   = 8'sd50;
            end else begin
                conv_features_in[f*8 +: 8] = 8'sd10;
                sc_features_in[f*8 +: 8]   = 8'sd5;
            end
        end

        @(negedge clk);
        valid_in = 1'b1;
        @(negedge clk);
        valid_in = 1'b0;

        while (!stage4_valid_out) @(posedge clk);
        #1;

        ch0_out = stage4_features_out[7:0];
        ch1_out = stage4_features_out[15:8];
        $display("  -> SC Output Ch 0: %d (Expected: 35)", ch0_out);
        $display("  -> SC Output Ch 1: %d (Expected: 127 - Saturated)", ch1_out);

        if (ch0_out !== 8'sd35 || ch1_out !== 8'sd127) begin
            $display("[ERROR] SC Addition Failed! Ch0=%d, Ch1=%d", ch0_out, ch1_out);
            error_count = error_count + 1;
        end else begin
            $display("[TEST 2 PASSED] ResNet Shortcut addition and saturation verified.");
        end

        // TEST CASE 3: 2D Spatial Max Pooling Test (2x2 Window)
        $display("\n[TEST 3] Testing 2D Spatial Max Pooling (4 pixels: 10, 45, 30, 22)...");
        #20;

        sc_en = 1'b0;
        pool_mode = `POOL_MODE_MAX;
        pool_width = 2;   // one 2x2 map: row 0 = 10, 45; row 1 = 30, 22
        @(negedge clk);
        layer_start = 1'b1;
        @(negedge clk);
        layer_start = 1'b0;
        mcd_en = 1'b0;

        // Step 0: Pixel = 10
        for (f = 0; f < `PF; f = f + 1) conv_features_in[f*8 +: 8] = 8'sd10;
        @(negedge clk);
        valid_in = 1'b1;

        // Step 1: Pixel = 45
        @(negedge clk);
        for (f = 0; f < `PF; f = f + 1) conv_features_in[f*8 +: 8] = 8'sd45;

        // Step 2: Pixel = 30
        @(negedge clk);
        for (f = 0; f < `PF; f = f + 1) conv_features_in[f*8 +: 8] = 8'sd30;

        // Step 3: Pixel = 22
        @(negedge clk);
        for (f = 0; f < `PF; f = f + 1) conv_features_in[f*8 +: 8] = 8'sd22;

        @(negedge clk);
        valid_in = 1'b0;

        while(!stage4_valid_out)@(posedge clk);
        #1;

        ch0_out = stage4_features_out[7:0];
        $display("  -> Max Pool Output: %d (Expected: 45)", ch0_out);

        if (ch0_out !== 8'sd45) begin
            $display("[ERROR] Max Pool Failed! Expected: 45, Got: %d", ch0_out);
            error_count = error_count + 1;
        end else begin
            $display("[TEST 3 PASSED] 2D Max Pooling verified.");
        end

        // TEST CASE 4: 2D Spatial Average Pooling Test (2x2 Window)
        $display("\n[TEST 4] Testing 2D Spatial Avg Pooling (4 pixels: 12, 24, 36, 48)...");
        #20;

        sc_en = 1'b0;
        pool_mode = `POOL_MODE_AVG;
        pool_width = 2;
        @(negedge clk);
        layer_start = 1'b1;
        @(negedge clk);
        layer_start = 1'b0;
        mcd_en = 1'b0;

        // Step 0: 12
        for (f = 0; f < `PF; f = f + 1) conv_features_in[f*8 +: 8] = 8'sd12;
        @(negedge clk);
        valid_in = 1'b1;

        // Step 1: 24
        @(negedge clk);
        for (f = 0; f < `PF; f = f + 1) conv_features_in[f*8 +: 8] = 8'sd24;

        // Step 2: 36
        @(negedge clk);
        for (f = 0; f < `PF; f = f + 1) conv_features_in[f*8 +: 8] = 8'sd36;

        // Step 3: 48 (Window Complete: Sum=120, Avg=30)
        @(negedge clk);
        for (f = 0; f < `PF; f = f + 1) conv_features_in[f*8 +: 8] = 8'sd48;

        @(negedge clk);
        valid_in = 1'b0;

        while (!stage4_valid_out) @(posedge clk);
        #1;

        ch0_out = stage4_features_out[7:0];
        $display("  -> Avg Pool Output: %d (Expected: 30)", ch0_out);

        if (ch0_out !== 8'sd30) begin
            $display("[ERROR] Avg Pool Failed! Expected: 30, Got: %d", ch0_out);
            error_count = error_count + 1;
        end else begin
            $display("[TEST 4 PASSED] 2D Average Pooling verified.");
        end

        // TEST CASE 5: Integrated Bayesian Dropout Masking Test
        $display("\n[TEST 5] Testing Integrated Bayesian Dropout Masking with Stage 2...");
        #20;
        // Start Stage 2 PRNG Sampler to fill FIFO with random masks
        @(negedge clk);
        sampler_en = 1'b1;
        while(sampler_mask_count < 5) @(posedge clk); //Wait for masks

        sc_en = 1'b0;
        pool_mode = `POOL_MODE_BYPASS;
        mcd_en = 1'b1;

        // Controller requests a new filter-wise mask for this PF-filter tile.
        // FIFO is FWFT: the head word is applied, then popped on this edge.
        @(negedge clk);
        mask_load = 1'b1;
        applied_mask = sampler_mask_out;
        pop_count = 0;
        @(negedge clk);
        mask_load = 1'b0;

        $display("  -> Applied Mask: 0x%016X", applied_mask[63:0]);

        // Two spatial pixels of the same tile must share the same mask (Eq. 2: O = Y * M)
        for (p = 0; p < 2; p = p + 1) begin
            pix_val = (p == 0) ? 8'sd50 : -8'sd30;
            for (f = 0; f < `PF; f = f + 1) conv_features_in[f*8 +: 8] = pix_val;

            @(negedge clk);
            valid_in = 1'b1;
            @(negedge clk);
            valid_in = 1'b0;

            while (!stage4_valid_out) @(posedge clk);
            #1;

            $display("  -> Pixel %0d (in=%0d): Output Ch 0: %0d | Output Ch 2: %0d", p, pix_val,
                     $signed(stage4_features_out[7:0]), $signed(stage4_features_out[23:16]));

            for (f = 0; f < `PF; f = f + 1) begin
                if (applied_mask[f] == 1'b1 && stage4_features_out[f*8 +: 8] !== pix_val) begin
                    $display("[ERROR] Pixel %0d: Kept channel %0d corrupted! Got: %0d", p, f, $signed(stage4_features_out[f*8 +: 8]));
                    t5_errors = t5_errors + 1;
                end else if (applied_mask[f] == 1'b0 && stage4_features_out[f*8 +: 8] !== 8'sd0) begin
                    $display("[ERROR] Pixel %0d: Dropped channel %0d not zeroed! Got: %0d", p, f, $signed(stage4_features_out[f*8 +: 8]));
                    t5_errors = t5_errors + 1;
                end
            end
        end

        if (pop_count !== 1) begin
            $display("[ERROR] Expected exactly 1 mask pop for the tile, got %0d", pop_count);
            t5_errors = t5_errors + 1;
        end

        error_count = error_count + t5_errors;
        if (t5_errors == 0) begin
            $display("[TEST 5 PASSED] Integrated Stage 2 & Stage 4 filter-wise Dropout Masking verified.");
        end

        // TEST CASE 6: Raster 2x2 pooling over a wide map (W=100, H=6), max then avg,
        // random data and random valid gaps. The unit holds one row of pair results.
        $display("\n[TEST 6] Raster 2x2 pooling, %0dx%0d map, random data and valid gaps...", T6_H, T6_W);
        mcd_en = 1'b0;
        sc_en = 1'b0;
        t6_errors = 0;
        for (t6_mode = 0; t6_mode < 2; t6_mode = t6_mode + 1) begin
            for (k6 = 0; k6 < T6_H*T6_W*NL6; k6 = k6 + 1) t6_pix[k6] = $random;
            for (r6 = 0; r6 < T6_H/2; r6 = r6 + 1)
                for (c6 = 0; c6 < T6_W/2; c6 = c6 + 1)
                    for (l6 = 0; l6 < NL6; l6 = l6 + 1) begin
                        m6 = t6_pix[((2*r6)*T6_W + 2*c6)*NL6 + l6];
                        sum6 = 0;
                        for (k6 = 0; k6 < 4; k6 = k6 + 1) begin
                            v6 = t6_pix[((2*r6 + k6/2)*T6_W + 2*c6 + k6%2)*NL6 + l6];
                            if (v6 > m6) m6 = v6;
                            sum6 = sum6 + v6;
                        end
                        // avg: arithmetic shift of the 4-pixel sum (floor), as the RTL
                        t6_exp[(r6*(T6_W/2) + c6)*NL6 + l6] = (t6_mode == 0) ? m6 : (sum6 >>> 2);
                    end
            pool_mode = (t6_mode == 0) ? `POOL_MODE_MAX : `POOL_MODE_AVG;
            pool_width = T6_W;
            @(negedge clk);
            layer_start = 1'b1;
            @(negedge clk);
            layer_start = 1'b0;
            t6_seen = 0;
            t6_on = 1'b1;
            for (k6 = 0; k6 < T6_H*T6_W; k6 = k6 + 1) begin
                for (l6 = 0; l6 < NL6; l6 = l6 + 1) conv_features_in[l6*8 +: 8] = t6_pix[k6*NL6 + l6];
                valid_in = 1'b1;
                @(negedge clk);
                if (($random & 3) == 0) begin
                    valid_in = 1'b0;
                    @(negedge clk);
                end
            end
            valid_in = 1'b0;
            repeat (8) @(negedge clk);
            t6_on = 1'b0;
            if (t6_seen !== (T6_H/2)*(T6_W/2)) begin
                $display("[ERROR] Mode %0d: %0d pooled outputs, expected %0d", t6_mode, t6_seen, (T6_H/2)*(T6_W/2));
                t6_errors = t6_errors + 1;
            end
        end
        error_count = error_count + t6_errors;
        if (t6_errors == 0)
            $display("[TEST 6 PASSED] Raster max and avg pooling match the reference (%0d outputs each).", (T6_H/2)*(T6_W/2));

        // Final Summary
        #50;

        if (error_count == 0) begin
            $display("   ALL STAGE 4 TEST CASES PASSED PERFECTLY! (0 ERRORS)        ");
        end else begin
            $display("   TESTBENCH COMPLETED WITH %d ERRORS.                        ", error_count);
        end

        $finish;
    end
    
endmodule