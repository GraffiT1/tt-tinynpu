<!---

This file is used to generate your project datasheet. Please fill in the information below and delete any unused
sections.

You can also include images in this folder and reference them in the markdown. Each image must be less than
512 kb in size, and the combined size of all images must be less than 1 MB.
-->

## How it works

TinyNPU is a small neural-network inference engine. It runs fully connected layers with
**int8 activations and int4 weights (W4A8)**, does the quantisation arithmetic in hardware and can
chain layers on-chip, so a whole small network runs with the host only supplying weights and the
input vector. The test suite runs a 64-64-10 network that recognises handwritten digits
(97.6 % on 450 held-out 8x8 digit images, measured with the bit-accurate model) and shows the
result on the demo board's 7-segment display. The 8x8 image is sent once and stays on the chip.

### Datapath

- **4 MAC lanes.** Each lane multiplies one int8 activation by one int4 weight per clock and adds
  the product to a 20-bit accumulator (three pipeline stages). The four lanes compute four output
  neurons in parallel, i.e. 4 MACs per clock.
- **Weight store.** Each lane holds 16 weights in a circular shift register. Every MAC step
  rotates it by one tap, so after a 16-step pass the weights are back in place and can be reused
  for the next input vector (weight-stationary). Layers wider than 16 inputs are processed in
  chunks of 16: the accumulators simply keep their value between chunks.
- **Two activation buffers (ping-pong).** Buffer A holds 16, 32 or 64 bytes (a whole 8x8 image),
  buffer B holds 16, 32 or 64 bytes (a hidden layer of up to 64 neurons); `CONFIG` and `CONFIG_B`
  set the lengths.
  Each buffer is a ring: `RUN` takes 16 activations from the source buffer at one per clock,
  without the host, and rotates the ring by 16 bytes. A 64-byte input is therefore consumed in
  four `RUN`s, one per weight chunk, and is then back at its start for the next group of neurons.
  Results can be pushed into the other buffer and the two swapped, so the outputs of one layer
  become the inputs of the next on-chip.
- **Requantisation.** For each lane: `y = sat8(relu((acc * scale + round) >> shift))` with an
  8-bit unsigned scale per lane (per-channel scaling), a shared 4-bit shift, round-half-up,
  optional ReLU and saturation to int8. One shared shift-add unit serves the four lanes in turn.
  Biases are loaded into the accumulators as 16-bit values before a pass.
  The multiply takes two scale bits per clock and the shift is a barrel shifter, so a lane takes
  8 clocks whatever the shift (TinyNPU v2: 12 to 27).
- **Flags.** `SAT` (`uio[2]`) goes high when a result was clipped to the int8 range and `OVF`
  (`uio[3]`) when a 20-bit accumulator overflowed. Both stay high until `CLEAR` bit 1, so one
  look after an inference tells whether the network's scaling fits. The self-test does not set them.
- **Argmax.** A running maximum over selected results gives the index of the winning output.
  By default `uo_out` shows that index as a 7-segment digit.
- **Zero-skipping.** When enabled, a MAC step whose activation is zero stops after the first
  pipeline stage. The result is identical, but the product registers and accumulator adders stay
  idle, which saves switching energy on the sparse activations that ReLU produces. It can be switched on and off,
  so the saving can be measured on the bench.
- **Sliding window.** `SHIFT_IN` pushes a new sample into the source buffer and drops the oldest
  one. Together with `RUN` (and 16-byte buffers) this is a 4-channel, 16-tap FIR filter / 1-D
  convolution over a sample stream.
- **Performance counters.** A 24-bit clock counter and a 16-bit counter of executed (not skipped)
  MAC steps measure how busy the lanes are for a given workload.
- **Built-in self-test.** A 16-bit LFSR fills weights and activations, the engine runs and
  requantises, and a 16-bit MISR compresses accumulators and results. After 256 passes the
  signature is compared with a constant: `BIST_PASS` shows the verdict. In loop mode the test
  repeats until the next command and `HEARTBEAT` toggles once per pass, which gives a steady
  workload for measuring maximum clock frequency and supply current (energy per MAC). The
  self-test sets both buffers to 16 bytes; it exercises the lanes, the weight store, the
  requantiser and the low 16 bytes of each buffer.

`rst_n` and the strobe are synchronised to `clk`; all other state is fully synchronous.

### Host interface

The host puts a byte on `ui_in`, sets `uio[1]` to 1 for a command byte or 0 for a payload byte,
and then **toggles `uio[0]`**. Data must be stable before the toggle and the toggles must be at
least 3 clocks apart, so the host does not need to be synchronous to `clk`. While `BUSY`
(`uio[4]`) is high the chip ignores bytes.

| Command | Byte | Payload | Effect |
|---------|------|---------|--------|
| NOP | `0x00` | - | Nothing; also ends a looping self-test |
| CLEAR | `0x1n` | - | bit 0: clear accumulators, bit 1: reset argmax and the two flags, bit 2: clear and start counters, bit 3: select buffer A as source |
| LOAD_W | `0x20` | 32 bytes | For tap 0..15: `{w1, w0}` then `{w3, w2}` (int4 each) |
| LOAD_BIAS | `0x30` | 8 bytes | Lane 0..3: int16 bias, low byte first, into the accumulators |
| STREAM | `0x4n` | 16 bytes | Activations from the host; bit 1: MAC step per byte, bit 0: store in the destination buffer |
| RUN | `0x5n` | - | 16 MAC steps from the source buffer; bit 0: then requantise, bit 1: then push |
| SET_SCALE | `0x60` | 5 bytes | `{relu, 3'b0, shift[3:0]}`, then scale of lane 0..3 |
| REQUANT | `0x7n` | - | Requantise the 4 accumulators into the result registers; bit 0: then push |
| PUSH | `0x80` | - | Push the 4 results into the destination buffer |
| SWAP | `0x90` | - | Swap source and destination buffer |
| READ | `0xAn` | - | Select what `uo_out` shows (see below) |
| BIST | `0xBn` | - | Run the self-test; bit 0: loop until the next command |
| SHIFT_IN | `0xC0` | 1 byte | Push one sample into the source buffer (sliding window) |
| SET_MASK | `0xDn` | - | Lanes that take part in the argmax |
| CONFIG | `0xEn` | - | bit 0: enable zero-skipping, bit 1: buffer B is 32 bytes (else 16), bits 3:2: buffer A is 16 / 32 / 64 bytes (0 / 1 / 2). After reset: `0xE0` |
| CONFIG_B | `0xFn` | - | Length of buffer B: 0 = 16, 1 = 32, 2 = 64 bytes (send it after `CONFIG`) |

| READ index | `uo_out` |
|------------|----------|
| 0-3 | Result of lane 0-3 (int8) |
| 4, 5 | Argmax index, argmax value |
| 6, 7 | Self-test signature, low and high byte |
| 8-10 | Clock counter, low to high byte (reading freezes the counters) |
| 11, 12 | MAC-step counter, low and high byte |
| 13 | Status: `{bist_done, bist_pass, bist_fail, argmax_valid, src_sel, relu, zero_skip, len_b != 0}` |
| 14 | Chip ID `0x50` (v2: `0x4F`) |
| 15 | Argmax index as a 7-segment digit, `-` when there is none yet (default after reset) |

## How to test

**Without a host program.** Reset the chip: the 7-segment display shows `-`. Put `0xB1` on the
input switches, set `uio[1]` high and toggle `uio[0]` once. The self-test now loops:
`BIST_DONE` (`uio[5]`) and `BIST_PASS` (`uio[6]`) go high after 256 passes (about 21,000 clocks)
and `HEARTBEAT` (`uio[7]`) toggles about every 83 clocks. Raising the clock frequency until
`BIST_PASS` drops gives the maximum frequency of that chip.

**With the RP2040 on the demo board.** `tools/tinynpu_host.py` contains a small MicroPython
driver for the byte protocol and the digits demo: it loads the quantised network from
`test/mlp_digits.json`, sends an 8x8 image and the recognised digit appears on the 7-segment
display. The expected results for every step come from the bit-accurate Python model in
`test/model.py`; `tools/train_digits.py` retrains and requantises the network.

The cocotb testbench checks the RTL (and the gate-level netlist) against the model: random
layers through every data path and buffer length, the complete digits network, the 64-byte
image buffer, the overflow and saturation flags, a FIR filter, zero-skipping, the counters and
the self-test.

## External hardware

None. The demo board's RP2040, input switches and 7-segment display are enough.
