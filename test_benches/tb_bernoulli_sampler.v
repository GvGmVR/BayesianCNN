`timescale 1ns / 1ps
`include "bcnn_pkg.vh"

module tb_bernoulli_sampler;

    reg clk; 
    reg rst_n;
    reg sampler_en;
    reg [`LFSR_WIDTH-1:0] seed_in;
    reg mask_pop;
    reg load_seed;

    wire [`PF-1:0] mask_out;
    wire mask_valid;
    wire mask_empty;
    wire mask_full;
    wire [`MASK_FIFO_ADDR:0] mask_count;
    wire sampler_ready;

    // Independent reference model of the mask stream (LFSR + warm-up + SIPO order)
    reg [`LFSR_WIDTH-1:0] ref_state;
    reg [`PF-1:0] ref_word;
    integer ref_words, warm_cycles, k;
    integer w,b,ones_count, total_bits,error_count;

    task ref_seed(input [`LFSR_WIDTH-1:0] seed);
        integer n;
        begin
            ref_state = (|seed) ? seed : 128'hACE1_BEEF_CAFE_1234_5678_9ABC_DEF0_1357;
            for(n=0; n<`LFSR_WIDTH; n=n+1) ref_shift;
            ref_words = 0;
        end
    endtask

    task ref_shift;
        begin
            ref_state = {ref_state[`LFSR_WIDTH-2:0],
                         ref_state[`LFSR_TAP1]^ref_state[`LFSR_TAP2]^ref_state[`LFSR_TAP3]^ref_state[`LFSR_TAP4]};
        end
    endtask

    // Next PF-bit word: first bit lands in the MSB (SIPO shifts left)
    task ref_next;
        integer n;
        begin
            for(n=0; n<`PF; n=n+1) begin
                ref_word = {ref_word[`PF-2:0], ref_state[`LFSR_WIDTH-1]};
                ref_shift;
            end
            ref_words = ref_words + 1;
        end
    endtask

    task check_word(input [`PF-1:0] got);
        begin
            ref_next;
            if(got !== ref_word) begin
                $display("[ERROR] Mask word %0d: got 0x%0h, expected 0x%0h", ref_words-1, got, ref_word);
                error_count = error_count + 1;
            end
        end
    endtask

    bernoulli_sampler #(
        .PF(`PF),
        .LFSR_WIDTH(`LFSR_WIDTH),
        .N_LFSR(`N_LFSR),
        .FIFO_DEPTH(`MASK_FIFO_DEPTH),
        .FIFO_ADDR(`MASK_FIFO_ADDR)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .sampler_en(sampler_en),
        .load_seed(load_seed),
        .seed_in(seed_in),
        .mask_pop(mask_pop),
        .mask_out(mask_out),
        .mask_valid(mask_valid),
        .mask_empty(mask_empty),
        .mask_full(mask_full),
        .mask_count(mask_count),
        .sampler_ready(sampler_ready)
    );

    always #2.27 clk = ~ clk;

    reg [`PF-1:0] popped_word;
    real measured_prob;

    // Timeout
    initial begin 
        #1000000;
        $display("[ERROR] Timeout");
        $finish;
    end

    initial begin 
        $dumpfile("sim/stage2/stage2_simulation.vcd");
        $dumpvars(0, tb_bernoulli_sampler);
        clk = 0;
        rst_n = 0;
        sampler_en = 0;
        load_seed = 0;
        seed_in = {{(`LFSR_WIDTH-16){1'b0}},16'hACE1};
        mask_pop = 0;
        error_count=0;
        ones_count=0;
        total_bits=0;

         $display("===== STARTING STAGE 2 (BERNOULLI SAMPLER & PRNG) TESTBENCH =====");

         // TEST CASE 1: Reset & Idle Verification
         #10 rst_n = 1;
         #10;
         if(!mask_empty || mask_full || mask_count !==0)begin 
            $display("[ERROR] Reset state invalid! Empty=%b, Full=%b, Count=%d", mask_empty, mask_full, mask_count);
            error_count = error_count + 1;
         end else begin 
            $display("[TEST 1 PASSED] Reset & Idle state verified.");
         end

        // TEST CASE 2 & 3: Background Generation & FIFO Filling
        $display("\n[TEST 2 & 3] Enabling Sampler & generating masks into FIFO...");
        ref_seed(128'd0); // reset seed = DEFAULT_SEED
        @(negedge clk);
        sampler_en=1;
        // D14: LFSR_WIDTH warm-up cycles with no mask produced
        warm_cycles = 0;
        while(!sampler_ready) begin
            @(negedge clk);
            warm_cycles = warm_cycles + 1;
            if(mask_count != 0) begin
                $display("[ERROR] Mask word produced during warm-up");
                error_count = error_count + 1;
            end
        end
        if(warm_cycles != `LFSR_WIDTH) begin
            $display("[ERROR] Warm-up lasted %0d cycles, expected %0d", warm_cycles, `LFSR_WIDTH);
            error_count = error_count + 1;
        end else begin
            $display("  -> Warm-up: %0d cycles discarded before the first mask bit.", warm_cycles);
        end

        // FIFO accumulates min 5 words (5 * 64 cycles = ~320 cycles)
        while (mask_count < 5) begin
            @(posedge clk);
        end
        $display("  -> SIPO accumulated %d 64-bit mask words successfully.", mask_count);

        $display("  -> Filling FIFO to capacity (%d words)...", `MASK_FIFO_DEPTH);
        while(!mask_full) begin
            @(posedge clk);
        end
        $display("[TEST 2 & 3 PASSED] FIFO filled to capacity. Backpressure verified (mask_full = 1).");

        // TEST CASE 4: Pop and Read Masks from FIFO
        // FIFO is first-word-fall-through: read the head word, then pop it for exactly one cycle.
        // Stimulus changes on the falling edge so the DUT samples stable inputs.
        $display("\n[TEST 4] Popping 5 mask words from FIFO for Stage 4...");

        for (w=0;w<5;w=w+1) begin 
            @(negedge clk);
            while (mask_empty || !mask_valid) @(negedge clk);
            popped_word = mask_out;
            mask_pop = 1;
            @(negedge clk);
            mask_pop = 0;
            $display("  -> Popped Mask Word %0d: 0x%016X (Count Remaining: %0d)", w, popped_word, mask_count);
            check_word(popped_word);
            if(popped_word == {`PF{1'b0}})begin 
                $display("[WARNING] Popped all-zero mask word (unlikely with valid LFSR).");
            end
        end

        $display("[TEST 4 PASSED] FIFO Pop interface verified.");
    
        // TEST CASE 5: Statistical Distribution Verification (p ~ 0.5)
        $display("\n[TEST 5] Statistical Monte Carlo Test (Sampling 4,096 bits)...");
        // Pop and evaluate 64 mask words = 64 * 64 = 4096 random bits.
        // The FIFO drains faster than the SIPO refills it (1 word / 64 cycles), so every
        // pop waits for a valid word; an empty FIFO reads as 0 and must never be counted.
        for (w=0;w<64;w=w+1) begin 
            @(negedge clk);
            while (mask_empty || !mask_valid) @(negedge clk);
            popped_word = mask_out;
            mask_pop = 1;
            @(negedge clk);
            mask_pop = 0;
            check_word(popped_word);
            for (b=0;b<`PF;b=b+1)begin 
                if(popped_word[b] == 1'b1) begin 
                    ones_count = ones_count + 1;    
                end
                total_bits = total_bits + 1;
            end
        end

        measured_prob = ones_count / (total_bits * 1.0);
        $display("  -> Total Bits Sampled: %d | Total 1s: %d", total_bits, ones_count);
        $display("  -> Measured Keep Probability p: %0.4f (Target: 0.5000)", measured_prob);

        if (measured_prob >= 0.45 && measured_prob <= 0.55) begin
            $display("[TEST 5 PASSED] Random distribution matches 50%% probability bounds (0.45 <= p <= 0.55).");
        end else begin
            $display("[ERROR] Probability skewed outside expected bounds! p = %0.4f", measured_prob);
            error_count = error_count + 1;
        end

        // TEST CASE 6: Seed Reload Verification
        $display("\n[TEST 6] Testing Seed Reload...");
        @(negedge clk);
        seed_in =  { {(`LFSR_WIDTH-16){1'b0}}, 16'hBEEF };
        load_seed=1;
        @(negedge clk);
        load_seed=0;
        if(mask_count != 0 || sampler_ready) begin
            $display("[ERROR] Seed load did not flush the FIFO / restart warm-up (count=%0d ready=%b)", mask_count, sampler_ready);
            error_count = error_count + 1;
        end
        ref_seed(seed_in);
        warm_cycles = 0;
        while(!sampler_ready) begin
            @(negedge clk);
            warm_cycles = warm_cycles + 1;
        end
        if(warm_cycles != `LFSR_WIDTH) begin
            $display("[ERROR] Re-seed warm-up lasted %0d cycles", warm_cycles);
            error_count = error_count + 1;
        end
        for (w=0;w<8;w=w+1) begin
            while (!mask_valid) @(negedge clk);
            popped_word = mask_out;
            mask_pop = 1;
            @(negedge clk);
            mask_pop = 0;
            check_word(popped_word);
        end
        $display("[TEST 6 PASSED] Seed reload flushes the FIFO, repeats warm-up, and the new stream matches the reference.");
    
        #50;
        if (error_count == 0) begin
            $display("   ALL STAGE 2 TEST CASES PASSED PERFECTLY! (0 ERRORS)        ");
        end else begin
            $display("   TESTBENCH COMPLETED WITH %d ERRORS.                        ", error_count);
        end

        $finish;
    end
endmodule