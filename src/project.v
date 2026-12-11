/*
 * TinyNPU v3 - a 4-lane W4A8 neural-network inference engine for Tiny Tapeout.
 *
 * Copyright (c) 2026 GraffiT1
 * SPDX-License-Identifier: Apache-2.0
 *
 * - 4 multiply-accumulate lanes: int8 activation x int4 weight, 20-bit accumulators
 * - 16-tap weight store per lane (circular shift registers, weight-stationary)
 * - two activation buffers (ping-pong) so layers chain on-chip: buffer A holds
 *   16, 32 or 64 bytes (a whole 8x8 image), buffer B holds 16, 32 or 64 bytes
 * - hardware requantisation: per-lane 8-bit scale, shared shift, round, ReLU, int8 saturation
 *   (radix-4 multiply and a one-clock barrel shift: 8 clocks per lane)
 * - sticky overflow and saturation flags on two pins
 * - argmax unit with 7-segment output, performance counters
 * - zero-skipping (idle multipliers on zero activations) and a shift-in mode
 *   that turns the source buffer into a sliding window (FIR / 1-D convolution)
 * - at-speed built-in self-test (LFSR stimulus, MISR signature, pass/fail pin, loop mode)
 *
 * Host interface: a byte on ui_in is taken on every toggle of uio[0];
 * uio[1] marks the byte as a command. See docs/info.md for the command set.
 */

`default_nettype none

module tt_um_graffit1_tinynpu (
    input  wire [7:0] ui_in,    // Dedicated inputs
    output wire [7:0] uo_out,   // Dedicated outputs
    input  wire [7:0] uio_in,   // IOs: Input path
    output wire [7:0] uio_out,  // IOs: Output path
    output wire [7:0] uio_oe,   // IOs: Enable path (active high: 0=input, 1=output)
    input  wire       ena,      // always 1 when the design is powered, so you can ignore it
    input  wire       clk,      // clock
    input  wire       rst_n     // reset_n - low to reset
);

  // ------------------------------------------------------------------
  // Constants
  // ------------------------------------------------------------------
  // One-hot control state: every decode is a single flip-flop output.
  localparam B_IDLE = 0;      // waiting for bytes from the host
  localparam B_RUN = 1;       // 16 MAC steps from the source buffer
  localparam B_FLUSH = 2;     // last products enter the accumulators
  localparam B_RQ_LOAD = 3;   // requantise: start a lane
  localparam B_RQ_MUL = 4;    // 4 radix-4 steps: acc * scale
  localparam B_RQ_SHIFT = 5;  // arithmetic shift right (barrel shifter, one clock)
  localparam B_RQ_ROUND = 6;  // add the rounding bit
  localparam B_RQ_WRITE = 7;  // ReLU, saturate, store, argmax
  localparam B_PUSH = 8;      // push the 4 results into the destination buffer
  localparam B_B_FILLW = 9;   // self-test: fill the weights from the LFSR
  localparam B_B_FILLA = 10;   // self-test: fill the activations from the LFSR
  localparam B_B_NEXT = 11;    // self-test: end of a pass
  localparam [11:0]
    S_IDLE     = 12'd1 << B_IDLE,
    S_RUN      = 12'd1 << B_RUN,
    S_FLUSH    = 12'd1 << B_FLUSH,
    S_RQ_LOAD  = 12'd1 << B_RQ_LOAD,
    S_RQ_MUL   = 12'd1 << B_RQ_MUL,
    S_RQ_SHIFT = 12'd1 << B_RQ_SHIFT,
    S_RQ_ROUND = 12'd1 << B_RQ_ROUND,
    S_RQ_WRITE = 12'd1 << B_RQ_WRITE,
    S_PUSH     = 12'd1 << B_PUSH,
    S_B_FILLW  = 12'd1 << B_B_FILLW,
    S_B_FILLA  = 12'd1 << B_B_FILLA,
    S_B_NEXT   = 12'd1 << B_B_NEXT;

  localparam [2:0] P_NONE = 3'd0,  // no payload expected
                   P_LW   = 3'd1,  // LOAD_W: 32 bytes
                   P_LB   = 3'd2,  // LOAD_BIAS: 8 bytes
                   P_ST   = 3'd3,  // STREAM: 16 bytes
                   P_SS   = 3'd4,  // SET_SCALE: 5 bytes
                   P_SI   = 3'd5;  // SHIFT_IN: 1 byte

  localparam [15:0] LFSR_SEED   = 16'hACE1;
  localparam [15:0] LFSR_POLY   = 16'hB400;
  localparam [15:0] MISR_SEED   = 16'hFFFF;
  localparam [31:0] BIST_SCALE  = 32'hC7E39DB5;  // per-lane scales used by the self-test
  localparam [3:0]  BIST_SHIFT  = 4'd13;
  localparam [15:0] BIST_GOLDEN = 16'h02A4;      // signature of one 256-pass block (test/model.py)

  // ------------------------------------------------------------------
  // Reset and host-byte synchronisers
  // ------------------------------------------------------------------
  // rst_n goes through a two-flop synchroniser. Three further stages give
  // three small synchronous reset trees instead of one large one; the control
  // state machine (rst_c) is released last.
  reg [4:0] rst_sync;
  always @(posedge clk) rst_sync <= {rst_sync[3:0], rst_n};
  wire rst_a = !rst_sync[2];  // self-test registers
  wire rst_b = !rst_sync[3];  // configuration, counters of the sequencer, argmax
  wire rst_c = !rst_sync[4];  // control state

  // A byte is valid on every toggle of uio[0]. The host changes ui_in and
  // uio[1] before the toggle, so they are stable when the edge is seen here.
  reg [2:0] stb_sync;
  always @(posedge clk) stb_sync <= {stb_sync[1:0], uio_in[0]};
  wire       stb = stb_sync[2] ^ stb_sync[1];

  // The byte and its command flag are captured one clock before `stb`, so
  // everything downstream starts from registers instead of the input pins.
  reg [7:0] rxd;
  reg       rxc;
  always @(posedge clk) begin
    if (stb_sync[1] ^ stb_sync[0]) begin
      rxd <= ui_in;
      rxc <= uio_in[1];
    end
  end

  // ------------------------------------------------------------------
  // State
  // ------------------------------------------------------------------
  reg [11:0] state;
  reg [2:0]  pay_mode;
  reg [5:0]  pay_idx;
  reg [1:0]  st_flags;     // STREAM: [1] accumulate, [0] store in the destination buffer
  reg [7:0]  hold;         // low byte of a 16-bit bias
  reg        relu;
  reg [3:0]  shift;
  reg [31:0] scale;        // 4 x 8-bit unsigned scale
  reg [3:0]  mask;         // lanes that take part in the argmax
  reg        src_sel;      // which activation buffer RUN reads
  reg        zero_skip;    // skip MAC steps whose activation is zero
  reg [1:0]  len_a;        // length of buffer A: 0 = 16, 1 = 32, 2 or 3 = 64 bytes
  reg [1:0]  len_b;        // length of buffer B: 0 = 16, 1 = 32, 2 or 3 = 64 bytes
  reg        run_q;
  reg        chain_rq, chain_push;
  reg [4:0]  cnt;
  reg [1:0]  rq_lane;
  reg [27:0] rq_a;
  reg [19:0] rq_acc;       // accumulator of the lane being requantised
  reg [7:0]  rq_scl;       // its scale, shifted out two bits per step
  reg        sat_flag;     // sticky: a result was clipped to int8
  reg        ovf_flag;     // sticky: a 20-bit accumulator overflowed
  reg        rq_rbit;
  reg [31:0] res;          // 4 x int8 results
  reg [7:0]  am_best;
  reg [3:0]  am_idx, am_cnt;
  reg        am_valid;
  reg [3:0]  out_sel;
  reg [7:0]  out_reg;
  reg [23:0] cyc;
  reg [15:0] macs;
  reg        count_en;
  reg [15:0] lfsr, misr;
  reg        bist_active, bist_loop, bist_done, bist_pass, bist_fail;
  reg [7:0]  pass_cnt;
  reg        heartbeat;

  // Datapath registers (no reset: always written before they are used)
  reg [255:0] wsr;         // 4 lanes x 16 taps x 4 bits, head tap at the low end
  reg [511:0] abuf0;       // buffer A: 64 bytes, head byte at the low end
  reg [511:0] abuf1;       // buffer B: 64 bytes
  reg [7:0]   act_q;       // activation and weights of the MAC step in flight
  reg [15:0]  w_q;
  reg         step_valid;
  reg [47:0]  prod;        // 4 x 12-bit products
  reg         prod_valid;
  reg [79:0]  acc;         // 4 x 20-bit accumulators

  // ------------------------------------------------------------------
  // Byte decoding
  // ------------------------------------------------------------------
  wire       byte_ok = stb && state[B_IDLE];
  wire       is_cmd  = byte_ok && rxc;
  // A payload is only pending while the chip is idle (every command that
  // starts work clears pay_mode), so the state does not need to be checked.
  wire       is_pay  = stb && !rxc && (pay_mode != P_NONE);
  wire [3:0] op      = rxd[7:4];

  wire cmd_clear = is_cmd && (op == 4'h1);
  wire mac_bus   = is_pay && (pay_mode == P_ST) && st_flags[1];
  wire push_bus  = is_pay && (pay_mode == P_ST) && st_flags[0];
  wire load_w    = is_pay && (pay_mode == P_LW);
  wire load_b    = is_pay && (pay_mode == P_LB) && pay_idx[0];

  wire shift_in  = is_pay && (pay_mode == P_SI);

  wire mac_run = run_q;  // registered copy of state[B_RUN]: it has a large fan-out
  wire mac_en  = mac_bus || mac_run;
  wire b_fillw = state[B_B_FILLW];
  wire b_filla = state[B_B_FILLA];
  wire acc_clr = (cmd_clear && rxd[0]) || (b_filla && (cnt == 5'd0));

  reg [5:0] pay_last;
  always @(*) begin
    case (pay_mode)
      P_LW:    pay_last = 6'd31;
      P_LB:    pay_last = 6'd7;
      P_ST:    pay_last = 6'd15;
      P_SI:    pay_last = 6'd0;
      default: pay_last = 6'd4;
    endcase
  end

  // ------------------------------------------------------------------
  // Activation buffers
  // ------------------------------------------------------------------
  wire [7:0] src_head  = src_sel ? abuf1[7:0] : abuf0[7:0];
  wire [7:0] act       = mac_run ? src_head : rxd;
  wire       a_push    = push_bus || state[B_PUSH] || b_filla;
  wire [7:0] push_byte = push_bus ? rxd : b_filla ? lfsr[7:0] : res[{cnt[1:0], 3'b000} +: 8];

  // Each buffer is a ring of bytes: a MAC step rotates it by one byte, a push
  // drops the oldest byte and enters a new one at the tail. The tail position
  // follows the configured length, so a shorter ring simply uses the low end
  // of the register. RUN always takes 16 steps: a 64-byte buffer is consumed
  // in four RUNs (with a new weight chunk for each) and is then back at its
  // start, ready for the next group of neurons.
  // SHIFT_IN pushes a host byte into the *source* buffer: the oldest sample
  // drops out, which makes the buffer a sliding window.
  wire       rot_a = mac_run && !src_sel;
  wire       rot_b = mac_run && src_sel;
  wire       sh_a  = rot_a || (a_push && src_sel) || (shift_in && !src_sel);
  wire       sh_b  = rot_b || (a_push && !src_sel) || (shift_in && src_sel);
  wire [7:0] in_a  = rot_a ? abuf0[7:0] : (a_push && src_sel) ? push_byte : rxd;
  wire [7:0] in_b  = rot_b ? abuf1[7:0] : (a_push && !src_sel) ? push_byte : rxd;

  always @(posedge clk) begin
    if (sh_a) begin
      abuf0 <= {in_a, abuf0[511:8]};
      if (len_a == 2'd1) abuf0[255:248] <= in_a;
      if (len_a == 2'd0) abuf0[127:120] <= in_a;
    end
    if (sh_b) begin
      abuf1 <= {in_b, abuf1[511:8]};
      if (len_b == 2'd1) abuf1[255:248] <= in_b;
      if (len_b == 2'd0) abuf1[127:120] <= in_b;
    end
  end

  // ------------------------------------------------------------------
  // MAC lanes
  // ------------------------------------------------------------------
  reg [19:0] acc_sel;  // accumulator of the lane being requantised
  always @(*) begin
    case (rq_lane)
      2'd0:    acc_sel = acc[19:0];
      2'd1:    acc_sel = acc[39:20];
      2'd2:    acc_sel = acc[59:40];
      default: acc_sel = acc[79:60];
    endcase
  end

  // MAC pipeline: (0) latch activation and weights, (1) multiply, (2) accumulate.
  // With zero-skipping a step whose (latched) activation is zero stops after
  // stage 0: its product would be zero, so the result is unchanged, but the
  // product registers and the accumulator adders do not toggle.
  wire step_go = step_valid && !(zero_skip && (act_q == 8'd0));

  always @(posedge clk) begin
    step_valid <= mac_en && !rst_c;
    prod_valid <= step_go && !rst_c;
    if (mac_en) act_q <= act;
  end

  wire [3:0] ovf_lane;
  genvar g;
  generate
    for (g = 0; g < 4; g = g + 1) begin : lane
      wire [3:0] w_head = wsr[g*64 +: 4];
      // Weight store: rotate on a MAC step, shift in on a load. A LOAD_W byte
      // carries two nibbles: even bytes feed lanes 0 and 1, odd bytes lanes 2 and 3.
      wire       w_sh = mac_en || b_fillw || (load_w && (pay_idx[0] == (g >= 2)));
      wire [3:0] w_in = mac_en  ? w_head :
                        b_fillw ? lfsr[g*4 +: 4] :
                        (g % 2 == 1) ? rxd[7:4] : rxd[3:0];
      wire signed [11:0] product = $signed(act_q) * $signed(w_q[g*4 +: 4]);
      wire [11:0] prod_q = prod[g*12 +: 12];
      wire [19:0] acc_g  = acc[g*20 +: 20];
      wire [19:0] acc_n  = acc_g + {{8{prod_q[11]}}, prod_q};
      assign ovf_lane[g] = prod_valid && (acc_g[19] == prod_q[11]) && (acc_n[19] != acc_g[19]);

      always @(posedge clk) begin
        if (w_sh) wsr[g*64 +: 64] <= {w_in, wsr[g*64+4 +: 60]};

        if (mac_en) w_q[g*4 +: 4] <= w_head;
        if (step_go) prod[g*12 +: 12] <= product;

        if (acc_clr) acc[g*20 +: 20] <= 20'd0;
        else if (load_b && (pay_idx[2:1] == g)) acc[g*20 +: 20] <= {{4{rxd[7]}}, rxd, hold};
        else if (prod_valid) acc[g*20 +: 20] <= acc_n;
      end
    end
  endgenerate

  // ------------------------------------------------------------------
  // Requantisation datapath (shared by the 4 lanes, one after the other)
  // ------------------------------------------------------------------
  // Multiply: 4 steps, two scale bits per step, most significant bits first.
  wire [27:0] acc_x   = {{8{rq_acc[19]}}, rq_acc};
  wire [27:0] mul_out = {rq_a[25:0], 2'b00} + (rq_scl[7] ? {acc_x[26:0], 1'b0} : 28'd0)
                                            + (rq_scl[6] ? acc_x : 28'd0);
  // Shift: the whole arithmetic shift in one clock; the last bit shifted out rounds the result.
  wire [27:0] shr_out = $signed(rq_a) >>> shift;
  wire [15:0] shr_x   = {rq_a[14:0], 1'b0};
  wire        shr_bit = shr_x[shift];           // bit (shift - 1) of rq_a, or 0
  wire [27:0] rnd_out = rq_a + {27'd0, rq_rbit};

  wire       sat_hi = !rq_a[27] && (|rq_a[26:7]);
  wire       sat_lo = rq_a[27] && !(&rq_a[26:7]);
  wire [7:0] sat_v  = (relu && rq_a[27]) ? 8'd0 : sat_hi ? 8'd127 : sat_lo ? 8'h80 : rq_a[7:0];

  wire       sat_clip = (sat_hi || sat_lo) && !(relu && rq_a[27]);

  wire am_take = mask[rq_lane] && (!am_valid || ($signed(sat_v) > $signed(am_best)));

  function [15:0] lfsr_step(input [15:0] x);
    lfsr_step = {1'b0, x[15:1]} ^ (x[0] ? LFSR_POLY : 16'd0);
  endfunction

  wire [11:0] state_ret = bist_active ? S_B_NEXT : S_IDLE;

  // ------------------------------------------------------------------
  // Control
  // ------------------------------------------------------------------
  always @(posedge clk) begin
    if (rst_c) begin
      state       <= S_IDLE;
      pay_mode    <= P_NONE;
      pay_idx     <= 6'd0;
      st_flags    <= 2'd0;
      src_sel     <= 1'b0;
      zero_skip   <= 1'b0;
      len_a       <= 2'd0;
      len_b       <= 2'd0;
      run_q       <= 1'b0;
      chain_rq    <= 1'b0;
      chain_push  <= 1'b0;
      count_en    <= 1'b0;
      bist_active <= 1'b0;
      bist_loop   <= 1'b0;
      bist_done   <= 1'b0;
      bist_pass   <= 1'b0;
      bist_fail   <= 1'b0;
      heartbeat   <= 1'b0;
    end else begin
      case (1'b1)
        state[B_IDLE]: begin
          if (is_cmd) begin
            pay_mode <= P_NONE;
            pay_idx  <= 6'd0;
            case (op)
              4'h1: begin  // CLEAR: [0] accumulators, [1] argmax and flags, [2] counters, [3] buffer select
                if (rxd[1]) begin
                  am_valid <= 1'b0;
                  am_cnt   <= 4'd0;
                  am_idx   <= 4'd0;
                  sat_flag <= 1'b0;
                  ovf_flag <= 1'b0;
                end
                if (rxd[2]) count_en <= 1'b1;
                if (rxd[3]) src_sel <= 1'b0;
              end
              4'h2: pay_mode <= P_LW;
              4'h3: pay_mode <= P_LB;
              4'h4: begin
                pay_mode <= P_ST;
                st_flags <= rxd[1:0];
              end
              4'h5: begin  // RUN: [0] then requantise, [1] then push
                state      <= S_RUN;
                run_q      <= 1'b1;
                cnt        <= 5'd15;
                chain_rq   <= rxd[0];
                chain_push <= rxd[1];
              end
              4'h6: pay_mode <= P_SS;
              4'h7: begin  // REQUANT: [0] then push
                state      <= S_RQ_LOAD;
                rq_lane    <= 2'd0;
                chain_push <= rxd[0];
              end
              4'h8: begin  // PUSH
                state <= S_PUSH;
                cnt   <= 5'd0;
              end
              4'h9: src_sel <= ~src_sel;  // SWAP
              4'hA: begin  // READ: select the byte shown on uo_out
                out_sel <= rxd[3:0];
                if (rxd[3] && (rxd[2:0] <= 3'd4)) count_en <= 1'b0;
              end
              4'hB: begin  // BIST: [0] loop until the next command
                bist_active <= 1'b1;
                bist_loop   <= rxd[0];
                bist_done   <= 1'b0;
                bist_pass   <= 1'b0;
                bist_fail   <= 1'b0;
                pass_cnt    <= 8'd0;
                lfsr        <= LFSR_SEED;
                misr        <= MISR_SEED;
                scale       <= BIST_SCALE;
                shift       <= BIST_SHIFT;
                relu        <= 1'b0;
                len_a       <= 2'd0;  // the self-test works on 16-byte buffers
                len_b       <= 2'd0;
                chain_rq    <= 1'b1;
                chain_push  <= 1'b0;
                state       <= S_B_FILLW;
                cnt         <= 5'd15;
              end
              4'hC: pay_mode <= P_SI;
              4'hD: mask <= rxd[3:0];  // SET_MASK
              4'hE: begin  // CONFIG: [0] zero-skipping, [1] buffer B length, [3:2] buffer A length
                zero_skip <= rxd[0];
                len_b     <= {1'b0, rxd[1]};
                len_a     <= rxd[3:2];
              end
              4'hF: len_b <= rxd[1:0];  // CONFIG_B: buffer B length (0 = 16, 1 = 32, 2 = 64 bytes)
              default: ;
            endcase
          end else if (is_pay) begin
            pay_idx <= pay_idx + 6'd1;
            if (pay_idx == pay_last) pay_mode <= P_NONE;
            if (pay_mode == P_LB && !pay_idx[0]) hold <= rxd;
            if (pay_mode == P_SS) begin
              if (pay_idx == 6'd0) begin
                relu  <= rxd[7];
                shift <= rxd[3:0];
              end else begin
                scale[{pay_idx[1:0] - 2'd1, 3'b000} +: 8] <= rxd;
              end
            end
          end
        end

        state[B_RUN]: begin
          cnt <= cnt - 5'd1;
          if (cnt == 5'd0) begin
            state <= S_FLUSH;
            run_q <= 1'b0;
            cnt   <= 5'd1;
          end
        end

        state[B_FLUSH]: begin  // two clocks: the last step leaves the MAC pipeline
          cnt     <= cnt - 5'd1;
          rq_lane <= 2'd0;
          if (cnt == 5'd0) begin
            heartbeat <= ~heartbeat;
            state     <= chain_rq ? S_RQ_LOAD : state_ret;
          end
        end

        state[B_RQ_LOAD]: begin
          rq_a   <= 28'd0;
          rq_acc <= acc_sel;
          rq_scl <= scale[{rq_lane, 3'b000} +: 8];
          cnt    <= 5'd3;
          state <= S_RQ_MUL;
          if (bist_active) misr <= lfsr_step(misr) ^ acc_sel[15:0] ^ {12'd0, acc_sel[19:16]};
        end

        state[B_RQ_MUL]: begin
          rq_a   <= mul_out;
          rq_scl <= {rq_scl[5:0], 2'b00};
          cnt    <= cnt - 5'd1;
          if (cnt == 5'd0) state <= S_RQ_SHIFT;
        end

        state[B_RQ_SHIFT]: begin
          rq_a    <= shr_out;
          rq_rbit <= shr_bit;
          state   <= S_RQ_ROUND;
        end

        state[B_RQ_ROUND]: begin
          rq_a  <= rnd_out;
          state <= S_RQ_WRITE;
        end

        state[B_RQ_WRITE]: begin
          res[{rq_lane, 3'b000} +: 8] <= sat_v;
          if (sat_clip && !bist_active) sat_flag <= 1'b1;
          if (mask[rq_lane]) am_cnt <= am_cnt + 4'd1;
          if (am_take) begin
            am_best  <= sat_v;
            am_idx   <= am_cnt;
            am_valid <= 1'b1;
          end
          if (bist_active) misr <= lfsr_step(misr) ^ {8'd0, sat_v};
          rq_lane <= rq_lane + 2'd1;
          cnt     <= 5'd0;
          if (rq_lane == 2'd3) state <= chain_push ? S_PUSH : state_ret;
          else state <= S_RQ_LOAD;
        end

        state[B_PUSH]: begin
          cnt <= cnt + 5'd1;
          if (cnt == 5'd3) state <= state_ret;
        end

        state[B_B_FILLW]: begin
          lfsr <= lfsr_step(lfsr);
          cnt  <= cnt - 5'd1;
          if (cnt == 5'd0) begin
            state <= S_B_FILLA;
            cnt   <= 5'd15;
          end
        end

        state[B_B_FILLA]: begin
          lfsr <= lfsr_step(lfsr);
          cnt  <= cnt - 5'd1;
          if (cnt == 5'd0) begin
            src_sel <= ~src_sel;
            state   <= S_RUN;
            run_q   <= 1'b1;
            cnt     <= 5'd15;
          end
        end

        state[B_B_NEXT]: begin
          pass_cnt <= pass_cnt + 8'd1;
          relu     <= ~relu;
          cnt      <= 5'd15;
          state    <= S_B_FILLW;
          if (pass_cnt == 8'd255) begin
            bist_done <= 1'b1;
            bist_pass <= (misr == BIST_GOLDEN);
            if (misr != BIST_GOLDEN) bist_fail <= 1'b1;
            lfsr <= LFSR_SEED;
            misr <= MISR_SEED;
            if (!bist_loop) begin
              bist_active <= 1'b0;
              state       <= S_IDLE;
            end
          end
        end

        default: state <= S_IDLE;
      endcase

      if ((|ovf_lane) && !bist_active) ovf_flag <= 1'b1;

      // Any command byte ends a running self-test.
      if (stb && rxc && bist_active) begin
        bist_active <= 1'b0;
        pay_mode    <= P_NONE;
        state       <= S_IDLE;
        run_q       <= 1'b0;
      end
    end

    // Earlier reset stages (the state machine is still held in reset by rst_c).
    if (rst_b) begin
      relu     <= 1'b0;
      shift    <= 4'd0;
      mask     <= 4'hF;
      am_idx   <= 4'd0;
      am_cnt   <= 4'd0;
      am_valid <= 1'b0;
      out_sel  <= 4'd15;
      cnt      <= 5'd0;
      rq_lane  <= 2'd0;
      sat_flag <= 1'b0;
      ovf_flag <= 1'b0;
    end
    if (rst_a) begin
      lfsr     <= LFSR_SEED;
      misr     <= MISR_SEED;
      pass_cnt <= 8'd0;
    end
  end

  // ------------------------------------------------------------------
  // Performance counters: clocks and executed (not skipped) MAC steps since
  // CLEAR[2], frozen by READ 8..12
  // ------------------------------------------------------------------
  always @(posedge clk) begin
    if (cmd_clear && rxd[2]) begin
      cyc  <= 24'd0;
      macs <= 16'd0;
    end else if (count_en) begin
      cyc <= cyc + 24'd1;
      if (step_go) macs <= macs + 16'd1;
    end
  end

  // ------------------------------------------------------------------
  // Output byte
  // ------------------------------------------------------------------
  reg [6:0] seg;
  always @(*) begin
    case (am_idx)
      4'h0: seg = 7'h3F;
      4'h1: seg = 7'h06;
      4'h2: seg = 7'h5B;
      4'h3: seg = 7'h4F;
      4'h4: seg = 7'h66;
      4'h5: seg = 7'h6D;
      4'h6: seg = 7'h7D;
      4'h7: seg = 7'h07;
      4'h8: seg = 7'h7F;
      4'h9: seg = 7'h6F;
      4'hA: seg = 7'h77;
      4'hB: seg = 7'h7C;
      4'hC: seg = 7'h39;
      4'hD: seg = 7'h5E;
      4'hE: seg = 7'h79;
      default: seg = 7'h71;
    endcase
  end

  wire busy = !state[B_IDLE];

  always @(posedge clk) begin
    case (out_sel)
      4'd0:  out_reg <= res[7:0];
      4'd1:  out_reg <= res[15:8];
      4'd2:  out_reg <= res[23:16];
      4'd3:  out_reg <= res[31:24];
      4'd4:  out_reg <= {4'd0, am_idx};
      4'd5:  out_reg <= am_best;
      4'd6:  out_reg <= misr[7:0];
      4'd7:  out_reg <= misr[15:8];
      4'd8:  out_reg <= cyc[7:0];
      4'd9:  out_reg <= cyc[15:8];
      4'd10: out_reg <= cyc[23:16];
      4'd11: out_reg <= macs[7:0];
      4'd12: out_reg <= macs[15:8];
      4'd13: out_reg <= {bist_done, bist_pass, bist_fail, am_valid, src_sel, relu, zero_skip, |len_b};
      4'd14: out_reg <= 8'h50;  // chip ID (v1: 8'h4E, v2: 8'h4F)
      default: out_reg <= {1'b0, am_valid ? seg : 7'h40};  // recognised class on the 7-segment display
    endcase
  end

  assign uo_out  = out_reg;
  assign uio_out = {heartbeat, bist_pass, bist_done, busy, ovf_flag, sat_flag, 2'b00};
  assign uio_oe  = 8'b1111_1100;

  // List all unused inputs to prevent warnings
  wire _unused = &{ena, uio_in[7:2], 1'b0};

endmodule
