# SPDX-FileCopyrightText: © 2026 GraffiT1
# SPDX-License-Identifier: Apache-2.0
"""MicroPython host driver for TinyNPU on the Tiny Tapeout demo board (RP2040).

Copy this file, test/model.py and test/mlp_digits.json to the board. Not yet tried on
hardware (the chip does not exist yet): the pin access goes through the three small
functions at the top, which use the Tiny Tapeout MicroPython SDK names.

    from tinynpu_host import TinyNPUHost
    npu = TinyNPUHost()
    print(npu.read(14))            # 0x4E
    print(npu.bist())              # True if the self-test signature matches
    print(npu.digit(image))        # image: 64 ints, 0..112
"""
import json

from ttboard.demoboard import DemoBoard

import model

tt = DemoBoard.get()


def _set_inputs(data, cmd, strobe):
    tt.ui_in.value = data
    tt.uio_in.value = (cmd << 1) | strobe


def _busy():
    return (int(tt.uio_out.value) >> 4) & 1


def _output():
    return int(tt.uo_out.value)


class TinyNPUHost:
    def __init__(self, project="tt_um_graffit1_tinynpu", clock_hz=20_000_000):
        getattr(tt.shuttle, project).enable()
        tt.uio_oe_pico.value = 0b0000_0011   # the RP2040 drives STROBE and CMD only
        tt.clock_project_PWM(clock_hz)
        tt.reset_project(True)
        self.strobe = 0
        _set_inputs(0, 0, 0)
        tt.reset_project(False)

    def byte(self, value, cmd):
        _set_inputs(value, cmd, self.strobe)   # data first ...
        self.strobe ^= 1
        _set_inputs(value, cmd, self.strobe)   # ... then the toggle
        while cmd and _busy():
            pass

    def op(self, op):
        for value, cmd in model.encode(op):
            self.byte(value, cmd)

    def read(self, index):
        self.byte(0xA0 | index, 1)
        return _output()

    def results(self):
        return [model.sext(self.read(i), 8) for i in range(4)]

    def bist(self, loop=False):
        self.byte(0xB0 | int(loop), 1)
        return None if loop else bool((int(tt.uio_out.value) >> 6) & 1)

    def digit(self, image, net=None):
        if net is None:
            with open("mlp_digits.json") as f:
                net = json.load(f)["net"]
        for op in model.mlp_program(net, image):
            if op[0] != "logits":
                self.op(op)
        self.read(15)                          # show the digit on the 7-segment display
        return self.read(4)
