# SPDX-FileCopyrightText: © 2026 GraffiT1
# SPDX-License-Identifier: Apache-2.0
"""Train a 64-H-10 MLP (H = 64 by default; HIDDEN=16 or 32 for smaller ones) on the scikit-learn 8x8 digits and quantise it for TinyNPU.

Weights become int4 with one scale per output neuron, activations int8.
Writes test/mlp_digits.json (network, a few test images and the measured accuracy).

    pip install scikit-learn numpy
    python tools/train_digits.py
"""
import json
import os
import sys

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "test"))
from model import mlp_infer  # noqa: E402

HIDDEN = int(os.environ.get("HIDDEN", "64"))   # 16, 32 or 64 neurons in the hidden layer
rng = np.random.default_rng(int(os.environ.get("SEED", "1")))
digits = load_digits()
X = (digits.data * 7).astype(np.int64)          # 0..112, fits int8
Xtr, Xte, ytr, yte = train_test_split(X, digits.target, test_size=0.25, random_state=0)
SX = 1 / 128.0                                  # real value of one input LSB


def fake_quant(w):
    """Per-row int4 quantisation; returns (quantised float weights, int weights, scales)."""
    s = np.abs(w).max(axis=1, keepdims=True) / 7.0 + 1e-12
    q = np.clip(np.round(w / s), -8, 7)
    return q * s, q.astype(np.int64), s[:, 0]


# --- quantisation-aware training (straight-through estimator), plain numpy ---
W1 = rng.normal(0, 0.3, (HIDDEN, 64)); b1 = np.zeros(HIDDEN)
W2 = rng.normal(0, 0.3, (10, HIDDEN)); b2 = np.zeros(10)
params = [W1, b1, W2, b2]
mom = [np.zeros_like(p) for p in params]
vel = [np.zeros_like(p) for p in params]
xf, onehot = Xtr * SX, np.eye(10)[ytr]
step = 0
for epoch in range(400):
    order = rng.permutation(len(xf))
    for i in range(0, len(order), 64):
        idx = order[i:i + 64]
        q1, q2 = fake_quant(W1)[0], fake_quant(W2)[0]
        h = np.maximum(xf[idx] @ q1.T + b1, 0)
        z = h @ q2.T + b2
        p = np.exp(z - z.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
        dz = (p - onehot[idx]) / len(idx)
        dh = (dz @ q2) * (h > 0)
        grads = [dh.T @ xf[idx], dh.sum(0), dz.T @ h, dz.sum(0)]
        step += 1
        for k, (prm, g) in enumerate(zip(params, grads)):   # Adam
            mom[k] = 0.9 * mom[k] + 0.1 * g
            vel[k] = 0.999 * vel[k] + 0.001 * g * g
            prm -= 0.01 * (mom[k] / (1 - 0.9 ** step)) / (np.sqrt(vel[k] / (1 - 0.999 ** step)) + 1e-8)

# --- convert to the integer network the chip runs ---
_, W1q, s1 = fake_quant(W1)
_, W2q, s2 = fake_quant(W2)
h_float = np.maximum((Xtr * SX) @ (W1q * s1[:, None]).T + b1, 0)
SH = np.percentile(h_float, 99.9) / 127.0       # real value of one hidden LSB
z_float = h_float @ (W2q * s2[:, None]).T + b2
SO = np.abs(z_float).max() / 127.0              # real value of one logit LSB


def layer(wq, s, bias, s_in, s_out, groups):
    ratio = s * s_in / s_out                    # requantisation factor per neuron
    shifts, scales = [], [0] * len(s)
    for rows in groups:
        shift = 15
        while shift > 0 and max(round(ratio[r] * 2 ** shift) for r in rows) > 255:
            shift -= 1
        shifts.append(shift)
        for r in rows:
            scales[r] = int(min(255, round(ratio[r] * 2 ** shift)))
    b = np.round(bias / (s * s_in)).astype(np.int64)
    assert np.abs(b).max() < 32768
    return {"weight": wq.tolist(), "bias": b.tolist(), "scale": scales, "shift": shifts}


net = {
    "layer1": layer(W1q, s1, b1, SX, SH, [range(4 * g, 4 * g + 4) for g in range(HIDDEN // 4)]),
    "layer2": layer(W2q, s2, b2, SH, SO, [range(0, 4), range(4, 8), range(8, 10)]),
}

pred = [mlp_infer(net, [int(v) for v in x])[1] for x in Xte]
accuracy = float(np.mean(np.array(pred) == yte))
float_acc = float(np.mean((np.maximum((Xte * SX) @ W1.T + b1, 0) @ W2.T + b2).argmax(1) == yte))
print(f"float accuracy {float_acc:.4f}, TinyNPU int4/int8 accuracy {accuracy:.4f} on {len(yte)} test images")

out = {
    "net": net,
    "float_accuracy": float_acc,
    "test_accuracy": accuracy,
    "test_images": len(yte),
    "samples": [{"image": [int(v) for v in Xte[i]], "label": int(yte[i])} for i in range(16)],
}
with open(os.environ.get("OUT", os.path.join(os.path.dirname(__file__), "..", "test", "mlp_digits.json")), "w") as f:
    json.dump(out, f, separators=(",", ":"))
