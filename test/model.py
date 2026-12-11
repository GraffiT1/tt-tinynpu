# SPDX-FileCopyrightText: © 2026 GraffiT1
# SPDX-License-Identifier: Apache-2.0
"""Bit-accurate Python reference model of TinyNPU (src/project.v).

The chip is driven by "ops": small tuples such as ("load_w", W) or ("run", flags).
`encode(op)` turns an op into the (byte, is_command) pairs the host sends, and
`TinyNPU.apply(op)` executes it on the model, so the cocotb test and any host
driver share one description of the protocol.
"""

LFSR_SEED, LFSR_POLY, MISR_SEED = 0xACE1, 0xB400, 0xFFFF
BIST_SCALE, BIST_SHIFT, BIST_PASSES = (0xB5, 0x9D, 0xE3, 0xC7), 13, 256
SEVEN_SEG = [0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07,
             0x7F, 0x6F, 0x77, 0x7C, 0x39, 0x5E, 0x79, 0x71]

# READ indices
RD_RES0, RD_ARGMAX, RD_BEST, RD_MISR_LO, RD_MISR_HI = 0, 4, 5, 6, 7
RD_CYC0, RD_MACS0, RD_STATUS, RD_ID, RD_SEG = 8, 11, 13, 14, 15
CHIP_ID = 0x50


def sext(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def lfsr_step(x):
    return (x >> 1) ^ (LFSR_POLY if x & 1 else 0)


def requant(acc, scale, shift, relu):
    """acc (20-bit signed) -> int8: multiply, round-half-up shift, ReLU, saturate."""
    v = sext(acc, 20) * scale
    if shift:
        v = (v + (1 << (shift - 1))) >> shift
    if relu and v < 0:
        return 0
    return max(-128, min(127, v))


def requant_clips(acc, scale, shift, relu):
    """True if the int8 saturation changes the result (ReLU clamping does not count)."""
    v = sext(acc, 20) * scale
    if shift:
        v = (v + (1 << (shift - 1))) >> shift
    return not (relu and v < 0) and not -128 <= v <= 127


def encode(op):
    """Return the list of (byte, is_command) pairs for one op."""
    name, *args = op
    if name == "clear":       # bits: 1 accumulators, 2 argmax, 4 counters, 8 buffer select
        return [(0x10 | args[0], 1)]
    if name == "load_w":      # W[lane][tap], int4, 16 taps
        w = args[0]
        out = [(0x20, 1)]
        for tap in range(16):
            out.append(((w[1][tap] & 15) << 4 | (w[0][tap] & 15), 0))
            out.append(((w[3][tap] & 15) << 4 | (w[2][tap] & 15), 0))
        return out
    if name == "load_bias":   # 4 x int16
        out = [(0x30, 1)]
        for b in args[0]:
            out += [(b & 0xFF, 0), ((b >> 8) & 0xFF, 0)]
        return out
    if name == "stream":      # 16 x int8, flags: 2 accumulate, 1 store in destination buffer
        return [(0x40 | args[1], 1)] + [(x & 0xFF, 0) for x in args[0]]
    if name == "run":         # flags: 1 then requantise, 2 then push
        return [(0x50 | args[0], 1)]
    if name == "set_scale":   # relu, shift, 4 x uint8 scale
        relu, shift, scale = args
        return [(0x60, 1), ((relu << 7) | shift, 0)] + [(m, 0) for m in scale]
    if name == "requant":     # flags: 1 then push
        return [(0x70 | args[0], 1)]
    if name == "push":
        return [(0x80, 1)]
    if name == "swap":
        return [(0x90, 1)]
    if name == "set_mask":
        return [(0xD0 | args[0], 1)]
    if name == "shift_in":    # one int8 sample into the source buffer (sliding window)
        return [(0xC0, 1), (args[0] & 0xFF, 0)]
    if name == "config":      # bit 0: zero-skipping, bit 1: buffer B is 32 bytes, bits 3:2: buffer A is 16/32/64 bytes
        return [(0xE0 | args[0], 1)]
    if name == "config_b":    # buffer B length: 0 = 16, 1 = 32, 2 = 64 bytes
        return [(0xF0 | args[0], 1)]
    raise ValueError(name)


class TinyNPU:
    def __init__(self):
        self.w = [[0] * 16 for _ in range(4)]      # head tap first
        self.abuf = [[0] * 64, [0] * 64]           # physical registers A and B, head byte first
        self.len_a, self.len_b = 0, 0              # configured lengths: A and B 16/32/64
        self.src = 0
        self.acc = [0] * 4
        self.res = [0] * 4
        self.scale, self.shift, self.relu, self.mask = [0] * 4, 0, 0, 0xF
        self.am_valid, self.am_idx, self.am_cnt, self.am_best = False, 0, 0, 0
        self.macs = 0
        self.zero_skip = 0
        self.sat_flag, self.ovf_flag = 0, 0       # sticky flags (pins uio[2] and uio[3])

    # -- datapath primitives ------------------------------------------
    def _mac(self, act):
        for lane in range(4):
            total = self.acc[lane] + sext(act, 8) * self.w[lane][0]
            if not -(1 << 19) <= total < (1 << 19):
                self.ovf_flag = 1
            self.acc[lane] = sext(total, 20)
            self.w[lane] = self.w[lane][1:] + self.w[lane][:1]
        if not (self.zero_skip and act & 0xFF == 0):   # skipped steps are not counted
            self.macs = (self.macs + 1) & 0xFFFF

    def buf_len(self, which):
        return (16, 32, 64, 64)[self.len_a if which == 0 else self.len_b]

    def _shift(self, which, byte):
        """One step of a buffer ring: everything moves one place, `byte` enters at the tail."""
        buf = self.abuf[which]
        buf.pop(0)
        buf.append(byte & 0xFF)
        n = self.buf_len(which)
        if n < len(buf):
            buf[n - 1] = byte & 0xFF

    def _push(self, byte):
        self._shift(1 - self.src, byte)

    def _run(self):
        for _ in range(16):                        # 16 steps; the ring rotates by 16 bytes
            head = self.abuf[self.src][0]
            self._mac(head)
            self._shift(self.src, head)

    def _requant(self):
        for lane in range(4):
            v = requant(self.acc[lane], self.scale[lane], self.shift, self.relu)
            if requant_clips(self.acc[lane], self.scale[lane], self.shift, self.relu):
                self.sat_flag = 1
            self.res[lane] = v
            if (self.mask >> lane) & 1:
                if not self.am_valid or v > self.am_best:
                    self.am_best, self.am_idx, self.am_valid = v, self.am_cnt, True
                self.am_cnt = (self.am_cnt + 1) & 15

    def _push_results(self):
        for v in self.res:
            self._push(v)

    # -- ops -----------------------------------------------------------
    def apply(self, op):
        name, *args = op
        if name == "clear":
            if args[0] & 1:
                self.acc = [0] * 4
            if args[0] & 2:
                self.am_valid, self.am_idx, self.am_cnt = False, 0, 0
                self.sat_flag, self.ovf_flag = 0, 0
            if args[0] & 4:
                self.macs = 0
            if args[0] & 8:
                self.src = 0
        elif name == "load_w":
            for lane in range(4):
                self.w[lane] = [sext(x, 4) for x in args[0][lane]]
        elif name == "load_bias":
            self.acc = [sext(sext(b, 16), 20) for b in args[0]]
        elif name == "stream":
            for x in args[0]:
                if args[1] & 2:
                    self._mac(x)
                if args[1] & 1:
                    self._push(x)
        elif name == "run":
            self._run()
            if args[0] & 1:
                self._requant()
                if args[0] & 2:
                    self._push_results()
        elif name == "set_scale":
            self.relu, self.shift, self.scale = args[0], args[1], list(args[2])
        elif name == "requant":
            self._requant()
            if args[0] & 1:
                self._push_results()
        elif name == "push":
            self._push_results()
        elif name == "swap":
            self.src ^= 1
        elif name == "set_mask":
            self.mask = args[0]
        elif name == "shift_in":
            self._shift(self.src, args[0])
        elif name == "config":
            self.zero_skip = args[0] & 1
            self.len_b = (args[0] >> 1) & 1
            self.len_a = (args[0] >> 2) & 3
        elif name == "config_b":
            self.len_b = min(args[0] & 3, 2)
        else:
            raise ValueError(name)

    def seven_seg(self):
        return SEVEN_SEG[self.am_idx] if self.am_valid else 0x40


def bist_signature():
    """MISR signature of one 256-pass self-test block."""
    lfsr, misr, relu = LFSR_SEED, MISR_SEED, 0
    for _ in range(BIST_PASSES):
        w = [[] for _ in range(4)]
        for _ in range(16):
            for lane in range(4):
                w[lane].append(sext(lfsr >> (4 * lane), 4))
            lfsr = lfsr_step(lfsr)
        acts = []
        for _ in range(16):
            acts.append(sext(lfsr, 8))
            lfsr = lfsr_step(lfsr)
        for lane in range(4):
            acc = sext(sum(a * x for a, x in zip(acts, w[lane])), 20) & 0xFFFFF
            misr = lfsr_step(misr) ^ (acc & 0xFFFF) ^ (acc >> 16)
            misr = lfsr_step(misr) ^ (requant(acc, BIST_SCALE[lane], BIST_SHIFT, relu) & 0xFF)
        relu ^= 1
    return misr


def mlp_program(net, image, zero_skip=0):
    """Ops that run the 64-H-10 digits MLP in `net` (H = 16, 32 or 64) on one 64-pixel image.

    The image is sent once and stays in buffer A; the hidden layer collects in buffer B.
    """
    l1, l2 = net["layer1"], net["layer2"]
    hidden = len(l1["bias"])
    ops = [("config", zero_skip | (2 if hidden == 32 else 0) | (2 << 2))]
    if hidden == 64:
        ops.append(("config_b", 2))
    ops += [("clear", 2 | 8), ("swap",)]                 # source = B, so STREAM fills A
    for c in range(4):
        ops.append(("stream", image[16 * c:16 * c + 16], 1))
    ops += [("swap",), ("set_mask", 0)]                  # source = A, results go to B
    for g in range(hidden // 4):                         # groups of 4 hidden neurons
        rows = range(4 * g, 4 * g + 4)
        ops.append(("load_bias", [l1["bias"][r] for r in rows]))
        ops.append(("set_scale", 1, l1["shift"][g], [l1["scale"][r] for r in rows]))
        for c in range(4):                               # 4 weight chunks of 16 inputs
            ops.append(("load_w", [l1["weight"][r][16 * c:16 * c + 16] for r in rows]))
            ops.append(("run", 3 if c == 3 else 0))      # last chunk: requantise and push
    ops.append(("swap",))                                # source = B (the hidden layer)
    chunks = hidden // 16
    for g in range(3):                                   # 10 outputs: 4 + 4 + 2
        rows = [4 * g + i for i in range(4)]
        zero = [0] * hidden
        ops.append(("load_bias", [l2["bias"][r] if r < 10 else 0 for r in rows]))
        ops.append(("set_scale", 0, l2["shift"][g], [l2["scale"][r] if r < 10 else 0 for r in rows]))
        ops.append(("set_mask", 0xF if g < 2 else 0x3))
        for c in range(chunks):
            w = [(l2["weight"][r] if r < 10 else zero)[16 * c:16 * c + 16] for r in rows]
            ops.append(("load_w", w))
            ops.append(("run", 1 if c == chunks - 1 else 0))
        ops.append(("logits", g))                        # marker: read the 4 results here
    return ops


def mlp_infer(net, image):
    """Run the MLP on the model; returns (logits, argmax)."""
    npu, logits = TinyNPU(), []
    for op in mlp_program(net, image):
        if op[0] == "logits":
            logits += npu.res
        else:
            npu.apply(op)
    return logits[:10], npu.am_idx


if __name__ == "__main__":
    print(f"BIST signature: 16'h{bist_signature():04X}")
