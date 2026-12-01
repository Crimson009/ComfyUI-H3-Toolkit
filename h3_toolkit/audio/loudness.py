"""ITU-R BS.1770-4 integrated loudness (LUFS), NumPy / SciPy only.

K-weighting + 400 ms blocks with 75 % overlap + absolute (-70 LUFS) and relative (-10 LU) gating.
Every channel has weight 1 (correct for mono and stereo; surround weights are not applied).
"""

import math

import numpy as np
from scipy import signal

ABS_GATE_LUFS = -70.0
REL_GATE_LU = -10.0


def _k_weighting_sos(fs):
    """The two BS.1770 biquads (shelving + RLB high-pass), valid for any sample rate."""
    # stage 1: high-frequency shelving
    db, f0, q = 3.999843853973347, 1681.974450955533, 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    vh = 10.0 ** (db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    s1 = [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
          1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    # stage 2: RLB high-pass
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / fs)
    a0 = 1.0 + k / q + k * k
    s2 = [1.0, -2.0, 1.0, 1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]
    return np.array([s1, s2], dtype=np.float64)


def integrated_lufs(x, fs):
    """Integrated loudness of x [channels, samples] in LUFS. -inf if silent or fully gated out."""
    if x.size == 0:
        return float("-inf")
    y = signal.sosfilt(_k_weighting_sos(fs), np.asarray(x, dtype=np.float64), axis=-1)
    block, step = int(round(0.400 * fs)), int(round(0.100 * fs))
    n = y.shape[-1]
    if n < block:  # shorter than one gating block: plain mean square of the whole clip
        z = float(np.sum(np.mean(y * y, axis=-1)))
        return -0.691 + 10.0 * math.log10(z) if z > 0.0 else float("-inf")
    csum = np.concatenate([np.zeros((y.shape[0], 1)), np.cumsum(y * y, axis=-1)], axis=-1)
    starts = np.arange(0, n - block + 1, step)
    z = ((csum[:, starts + block] - csum[:, starts]) / block).sum(axis=0)  # per block, summed over channels
    lk = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-20))
    keep = lk > ABS_GATE_LUFS
    if not keep.any():
        return float("-inf")
    rel_gate = -0.691 + 10.0 * math.log10(float(z[keep].mean())) + REL_GATE_LU
    keep &= lk > rel_gate
    if not keep.any():
        return float("-inf")
    return -0.691 + 10.0 * math.log10(float(z[keep].mean()))
