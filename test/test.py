# SPDX-FileCopyrightText: © 2026 GraffiT1
# SPDX-License-Identifier: Apache-2.0
"""cocotb tests for TinyNPU, checked against the bit-accurate model in model.py.

Gate-level simulation (make GATES=yes, run by the gds GitHub action) runs the
same tests with fewer random iterations and fewer digit images.
"""

import json
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge

import model
from model import TinyNPU, encode

GATE_LEVEL = os.environ.get("GATES") == "yes"
CLK_NS = 50  # 20 MHz


class Host:
    """Drives the byte interface: data on ui_in, uio[1] = command, toggle uio[0]."""

    def __init__(self, dut):
        self.dut = dut
        self.strobe = 0
        self.bytes_sent = 0

    async def reset(self):
        dut = self.dut
        cocotb.start_soon(Clock(dut.clk, CLK_NS, unit="ns").start())
        dut.ena.value = 1
        dut.ui_in.value = 0
        dut.uio_in.value = 0
        self.strobe = 0
        dut.rst_n.value = 0
        await ClockCycles(dut.clk, 10)
        await FallingEdge(dut.clk)
        dut.rst_n.value = 1
        await ClockCycles(dut.clk, 4)
        await FallingEdge(dut.clk)

    def busy(self):
        return (int(self.dut.uio_out.value) >> 4) & 1

    async def wait_idle(self, limit=100000):
        for _ in range(limit):
            if not self.busy():
                return
            await FallingEdge(self.dut.clk)
        raise AssertionError("chip stayed busy")

    async def byte(self, value, cmd):
        self.strobe ^= 1
        self.dut.ui_in.value = value
        self.dut.uio_in.value = (cmd << 1) | self.strobe
        self.bytes_sent += 1
        await ClockCycles(self.dut.clk, 3)
        await FallingEdge(self.dut.clk)
        if cmd:
            await self.wait_idle()

    async def op(self, op):
        for value, cmd in encode(op):
            await self.byte(value, cmd)

    async def read(self, index):
        await self.byte(0xA0 | index, 1)
        await FallingEdge(self.dut.clk)
        return int(self.dut.uo_out.value)

    async def read_results(self):
        return [model.sext(await self.read(i), 8) for i in range(4)]


def random_weights(rng):
    return [[rng.randint(-8, 7) for _ in range(16)] for _ in range(4)]


def random_acts(rng):
    return [rng.choice([rng.randint(-128, 127), rng.randint(0, 127), 0, 127, -128]) for _ in range(16)]


async def check_state(host, ref, what):
    got = await host.read_results()
    assert got == ref.res, f"{what}: results {got}, model {ref.res}"
    assert await host.read(model.RD_ARGMAX) == ref.am_idx, f"{what}: argmax index"
    assert await host.read(model.RD_SEG) == ref.seven_seg(), f"{what}: 7-segment"
    if ref.am_valid:
        assert model.sext(await host.read(model.RD_BEST), 8) == ref.am_best, f"{what}: argmax value"
    flags = (int(host.dut.uio_out.value) >> 2) & 3
    assert flags == ref.sat_flag | (ref.ovf_flag << 1), f"{what}: flags {flags}"


@cocotb.test()
async def test_reset_and_id(dut):
    """After reset the chip is idle, shows '-' on the 7-segment output and answers its ID."""
    host = Host(dut)
    await host.reset()
    assert int(dut.uio_oe.value) == 0xFC
    assert (int(dut.uio_out.value) >> 2) & 3 == 0, "flags are clear after reset"
    assert not host.busy()
    assert int(dut.uo_out.value) == 0x40, "7-segment output must show '-' before any inference"
    assert await host.read(model.RD_ID) == model.CHIP_ID


@cocotb.test()
async def test_random_layers(dut):
    """Random weights, biases, activations and scales through every data path."""
    host, ref, rng = Host(dut), TinyNPU(), random.Random(2026)
    await host.reset()

    async def do(op):
        ref.apply(op)
        await host.op(op)

    # Fill both buffers once at full length so no register is left undefined.
    await do(("config", 0xA))
    for _ in range(2):
        for _ in range(4):
            await do(("stream", [0] * 16, 1))
        await do(("swap",))

    for it in range(2 if GATE_LEVEL else 300):
        await do(("clear", 2 | 8 if it % 3 == 0 else 0))
        # Zero-skipping and buffer lengths (A: 16/32/64 bytes, B: 16/32 bytes).
        await do(("config", rng.randint(0, 1) | rng.choice([0, 0, 2]) | rng.choice([0, 0, 4, 8, 12])))
        await do(("set_mask", rng.choice([0xF, 0xF, 0x3, 0x5, 0x0])))
        await do(("set_scale", rng.randint(0, 1), rng.randint(0, 15), [rng.randint(0, 255) for _ in range(4)]))
        # Host-streamed pass, sometimes over several weight chunks.
        await do(("load_bias", [rng.randint(-32768, 32767) for _ in range(4)]))
        for _ in range(rng.randint(1, 3)):
            await do(("load_w", random_weights(rng)))
            await do(("stream", random_acts(rng), 2))
        await do(("requant", 0))
        await check_state(host, ref, f"iteration {it} streamed")

        # Buffer path: load activations, swap, run on-chip, chain requantise and push.
        for _ in range(ref.buf_len(1 - ref.src) // 16):
            await do(("stream", random_acts(rng), 1))
        await do(("swap",))
        await do(("clear", 1))
        for g in range(ref.buf_len(1 - ref.src) // 4):
            for c in range(ref.buf_len(ref.src) // 16):   # one weight chunk per 16 inputs
                if c == 0 or rng.random() < 0.5:
                    await do(("load_w", random_weights(rng)))
                await do(("run", 0))
            await do(("requant", 1))
            if g < 4:
                await check_state(host, ref, f"iteration {it} run {g}")
        # The pushed results are now the next layer's input.
        await do(("swap",))
        await do(("load_bias", [rng.randint(-2000, 2000) for _ in range(4)]))
        for c in range(ref.buf_len(ref.src) // 16):
            await do(("run", 0))
        await do(("requant", 0))
        await do(("push",))
        await check_state(host, ref, f"iteration {it} chained")

        # Sliding window: shift new samples into the source buffer and run again.
        for _ in range(rng.randint(1, 3)):
            await do(("shift_in", rng.randint(-128, 127)))
        await do(("clear", 1))
        await do(("run", 1))
        await check_state(host, ref, f"iteration {it} sliding window")


async def run_digits(dut, name, count):
    host = Host(dut)
    await host.reset()
    with open(os.path.join(os.path.dirname(__file__), name)) as f:
        data = json.load(f)
    correct = 0
    samples = data["samples"][:count]
    for n, sample in enumerate(samples):
        want_logits, want_digit = model.mlp_infer(data["net"], sample["image"])
        logits = []
        for op in model.mlp_program(data["net"], sample["image"]):
            if op[0] == "logits":
                logits += await host.read_results()
            else:
                await host.op(op)
        assert logits[:10] == want_logits, f"image {n}: logits {logits[:10]}, model {want_logits}"
        digit = await host.read(model.RD_ARGMAX)
        assert digit == want_digit
        assert await host.read(model.RD_SEG) == model.SEVEN_SEG[digit]
        correct += digit == sample["label"]
    dut._log.info(f"{name}: {correct}/{len(samples)} digits recognised, {host.bytes_sent} bytes sent")
    assert correct >= len(samples) - (0 if GATE_LEVEL else 2)


@cocotb.test()
async def test_digits_mlp(dut):
    """A quantised 64-64-10 MLP recognises handwritten digits; logits must match the model."""
    await run_digits(dut, "mlp_digits.json", 1 if GATE_LEVEL else 16)


@cocotb.test()
async def test_digits_mlp_h32(dut):
    """The 64-32-10 network of TinyNPU v2 runs unchanged."""
    await run_digits(dut, "mlp_digits_h32.json", 1 if GATE_LEVEL else 8)


@cocotb.test()
async def test_flags(dut):
    """uio[2] reports a clipped result, uio[3] an accumulator overflow; CLEAR[1] resets both."""
    host, ref = Host(dut), TinyNPU()
    await host.reset()

    async def do(op):
        ref.apply(op)
        await host.op(op)

    def flags():
        return (int(dut.uio_out.value) >> 2) & 3

    await do(("config", 0))
    await do(("stream", [127] * 16, 1))
    await do(("swap",))
    await do(("load_w", [[7] * 16, [-8] * 16, [1] * 16, [0] * 16]))
    await do(("set_scale", 0, 15, [1, 1, 1, 1]))
    await do(("clear", 1 | 2))
    await do(("run", 1))                      # small results: nothing clips
    await check_state(host, ref, "no flags")
    assert flags() == 0
    await do(("set_scale", 0, 0, [255, 255, 1, 1]))
    await do(("requant", 0))                  # lanes 0 and 1 clip to +127 / -128
    await check_state(host, ref, "saturation")
    assert flags() == 1 and ref.res[:2] == [127, -128]
    await do(("set_scale", 1, 0, [1, 255, 1, 1]))
    await do(("clear", 2))
    await do(("requant", 0))                  # ReLU clamps the negative lane: not a clip
    assert ref.sat_flag == 1                  # lane 0 (14224 * 1) still clips
    await check_state(host, ref, "relu")
    await do(("clear", 2))
    assert flags() == 0
    for _ in range(2 if GATE_LEVEL else 40):  # 40 x 16 x 127 x 7 leaves the 20-bit range
        await do(("run", 0))
    await do(("requant", 0))
    await check_state(host, ref, "overflow")
    if not GATE_LEVEL:
        assert flags() & 2 and ref.ovf_flag
    await do(("clear", 2))
    assert flags() == 0


@cocotb.test()
async def test_image_buffer(dut):
    """A 64-byte image is sent once; four RUNs per neuron group walk through it and
    leave it in place, so every group of a 64-input layer reuses the same image."""
    host, rng = Host(dut), random.Random(64)
    await host.reset()
    image = [rng.randint(-128, 127) for _ in range(64)]
    await host.op(("config", 2 | (2 << 2)))       # A: 64 bytes, B: 32 bytes
    await host.op(("clear", 8))
    await host.op(("swap",))
    for c in range(4):
        await host.op(("stream", image[16 * c:16 * c + 16], 1))
    await host.op(("swap",))
    await host.op(("set_scale", 0, 8, [64] * 4))  # sum * 64 >> 8 = sum / 4, rounded
    hidden = []
    for g in range(2 if GATE_LEVEL else 8):
        w = [[rng.randint(-8, 7) for _ in range(64)] for _ in range(4)]
        await host.op(("clear", 1))
        for c in range(4):
            await host.op(("load_w", [row[16 * c:16 * c + 16] for row in w]))
            await host.op(("run", 3 if c == 3 else 0))
        want = [model.requant(sum(a * b for a, b in zip(row, image)) & 0xFFFFF, 64, 8, 0) for row in w]
        got = await host.read_results()
        assert got == want, f"group {g}: {got}, expected {want}"
        hidden += want
    if GATE_LEVEL:
        return
    # The 32 results are now in buffer B: use them as the input of a second layer.
    await host.op(("swap",))
    w = [[rng.randint(-8, 7) for _ in range(32)] for _ in range(4)]
    await host.op(("clear", 1))
    await host.op(("set_scale", 0, 5, [8] * 4))
    for c in range(2):
        await host.op(("load_w", [row[16 * c:16 * c + 16] for row in w]))
        await host.op(("run", 1 if c == 1 else 0))
    want = [model.requant(sum(a * b for a, b in zip(row, hidden)) & 0xFFFFF, 8, 5, 0) for row in w]
    got = await host.read_results()
    assert got == want, f"second layer: {got}, expected {want}"


@cocotb.test()
async def test_fir_filter(dut):
    """SHIFT_IN + RUN is a 4-channel 16-tap FIR filter over a sample stream."""
    host, rng = Host(dut), random.Random(11)
    await host.reset()
    taps = random_weights(rng)
    samples = [rng.randint(-128, 127) for _ in range(8 if GATE_LEVEL else 60)]
    await host.op(("config", 0))                  # 16-byte buffers: a 16-sample window
    await host.op(("stream", [0] * 16, 1))        # start with an empty window
    await host.op(("swap",))
    await host.op(("load_w", taps))
    await host.op(("set_scale", 0, 5, [32] * 4))  # scale 32 >> 5 = 1: raw sums, saturated
    window = [0] * 16
    for n, x in enumerate(samples):
        window = window[1:] + [x]
        await host.op(("shift_in", x))
        await host.op(("clear", 1))
        await host.op(("run", 1))
        want = [max(-128, min(127, sum(t * s for t, s in zip(taps[ch], window)))) for ch in range(4)]
        got = await host.read_results()
        assert got == want, f"sample {n}: {got}, expected {want}"


@cocotb.test()
async def test_counters(dut):
    """The MAC-step and clock counters measure a known workload."""
    host, rng = Host(dut), random.Random(7)
    await host.reset()
    await host.op(("config", 0))
    await host.op(("load_w", random_weights(rng)))
    await host.op(("stream", random_acts(rng), 1))
    await host.op(("swap",))
    await host.op(("clear", 1 | 4))
    for _ in range(5):
        await host.op(("run", 0))
    await host.op(("stream", random_acts(rng), 2))
    macs = await host.read(model.RD_MACS0) | (await host.read(model.RD_MACS0 + 1) << 8)
    cycles = 0
    for i in range(3):
        cycles |= (await host.read(model.RD_CYC0 + i)) << (8 * i)
    assert macs == 5 * 16 + 16, f"MAC steps {macs}"
    assert 96 < cycles < 400, f"clock count {cycles}"
    await ClockCycles(dut.clk, 20)
    assert await host.read(model.RD_CYC0) == cycles & 0xFF, "counters must freeze after a read"

    # Zero-skipping: only non-zero activations cost a MAC step; the result is unchanged.
    acts = [0, 5, 0, 0, -3, 0, 0, 0, 127, 0, 0, 0, 0, -128, 0, 1]
    results = []
    for skip in (0, 1):
        await host.op(("config", skip))
        await host.op(("set_scale", 0, 3, [8] * 4))
        await host.op(("clear", 1 | 4))
        await host.op(("stream", acts, 2))
        await host.op(("requant", 0))
        results.append(await host.read_results())
        macs = await host.read(model.RD_MACS0)
        assert macs == (5 if skip else 16), f"zero_skip={skip}: {macs} MAC steps"
    assert results[0] == results[1], "zero-skipping must not change the result"


@cocotb.test()
async def test_bist(dut):
    """The self-test produces the model's signature, sets the pass pin, loops and aborts."""
    host = Host(dut)
    await host.reset()
    golden = model.bist_signature()

    await host.byte(0xB0, 1)  # single block; byte() returns when the chip is idle again
    uio = int(dut.uio_out.value)
    assert (uio >> 5) & 1, "bist_done"
    assert (uio >> 6) & 1, "bist_pass"
    assert (await host.read(model.RD_STATUS)) & 0xE0 == 0xC0, "status: done, pass, no failure"

    # Loop mode: the heartbeat pin toggles once per pass until a command arrives.
    host.strobe ^= 1
    dut.ui_in.value = 0xB1
    dut.uio_in.value = 2 | host.strobe
    await ClockCycles(dut.clk, 3)
    toggles, last = 0, (int(dut.uio_out.value) >> 7) & 1
    for _ in range(1200):
        await FallingEdge(dut.clk)
        now = (int(dut.uio_out.value) >> 7) & 1
        toggles += now != last
        last = now
    assert toggles >= 5, f"heartbeat toggled {toggles} times"
    assert host.busy()
    await host.byte(0x00, 1)  # NOP aborts the loop
    assert not host.busy()

    if GATE_LEVEL:
        return  # one full block is enough at gate level

    # A full block in loop mode ends with the same signature check.
    host.strobe ^= 1
    dut.ui_in.value = 0xB1
    dut.uio_in.value = 2 | host.strobe
    for _ in range(60000):
        await FallingEdge(dut.clk)
        if (int(dut.uio_out.value) >> 5) & 1:
            break
    assert (int(dut.uio_out.value) >> 6) & 1, "bist_pass after a looped block"
    await host.byte(0x00, 1)
    assert (await host.read(model.RD_STATUS)) & 0x20 == 0, "no failure recorded"
    dut._log.info(f"BIST signature 0x{golden:04X}")
