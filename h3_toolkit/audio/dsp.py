"""Audio DSP building blocks (NumPy / SciPy only, no ComfyUI or torch dependency).

Every function takes and returns float arrays shaped [channels, samples]. Nothing here changes the
length of the signal except `resample`, which returns round(samples * sr_out / sr_in) samples, so the
audio stays aligned with the video it belongs to.
"""

import math

import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d, uniform_filter1d

EPS = 1e-12


def db_to_lin(db):
    return 10.0 ** (db / 20.0)


def lin_to_db(x):
    return 20.0 * math.log10(max(float(x), EPS))


def peak_db(x):
    """Sample peak in dBFS (-inf for an empty or silent signal)."""
    if x.size == 0:
        return float("-inf")
    p = float(np.max(np.abs(x)))
    return float("-inf") if p <= 0.0 else lin_to_db(p)


def fix_length(x, n):
    """Trim or zero-pad the last axis to exactly n samples."""
    if x.shape[-1] == n:
        return x
    if x.shape[-1] > n:
        return x[..., :n]
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])])


# --------------------------------------------------------------------------------------------------
# Filtering
# --------------------------------------------------------------------------------------------------

def highpass(x, sr, cutoff_hz, order=4):
    """Zero-phase Butterworth high-pass (forward-backward, so no phase shift and no delay).

    Applied twice (forward + backward) the response is -6 dB at `cutoff_hz` and 2x steeper than `order`.
    """
    if cutoff_hz <= 0 or cutoff_hz >= sr / 2.0:
        return x
    sos = signal.butter(order, cutoff_hz, btype="highpass", fs=sr, output="sos")
    padlen = 3 * (2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum())))
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] > padlen:
        return signal.sosfiltfilt(sos, x, axis=-1)
    return signal.sosfilt(sos, x, axis=-1)  # too short for filtfilt: single pass


def resample(x, sr_in, sr_out):
    """Polyphase resampling. The output length is exactly round(n * sr_out / sr_in)."""
    if sr_in == sr_out:
        return x
    g = math.gcd(int(sr_in), int(sr_out))
    y = signal.resample_poly(np.asarray(x, dtype=np.float64), int(sr_out) // g, int(sr_in) // g, axis=-1)
    return fix_length(y, int(round(x.shape[-1] * sr_out / sr_in)))


# --------------------------------------------------------------------------------------------------
# Denoising (stationary spectral gating, no model)
# --------------------------------------------------------------------------------------------------

def spectral_denoise(x, sr, strength=0.5, noise_percentile=10.0):
    """Stationary spectral-subtraction denoiser.

    The noise spectrum is learnt from the quietest `noise_percentile` % of the frames of the clip
    itself (so it needs a few quiet moments to work well), then a smoothed spectral gain is applied.
    The same gain is applied to every channel, which keeps the stereo image intact.

    strength: 0 = off, 1 = strongest (over-subtraction x2 and up to 24 dB of attenuation). It is scaled
    down automatically when the clip has no clearly quiet passage (see "Confidence" below), and the
    denoiser is skipped altogether when it cannot tell noise from signal.
    Returns (y, info) with y having exactly the same length as x.
    """
    info = {"applied": False}
    if strength <= 0.0 or x.shape[-1] < 4096:
        return x, info
    n = x.shape[-1]
    n_fft = 1 << max(8, int(round(math.log2(sr * 0.040))))  # ~40 ms: 2048 @ 48 kHz
    hop = n_fft // 4
    _, _, spec = signal.stft(x, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop,
                             boundary="zeros", padded=True)  # [C, F, frames]
    power = np.mean(np.abs(spec) ** 2, axis=0)  # [F, frames], linked across channels
    frames = power.shape[1]
    energy = power.sum(axis=0)
    n_noise = int(min(frames, max(4, round(frames * noise_percentile / 100.0))))
    quiet = np.argsort(energy)[:n_noise]
    noise = power[:, quiet].mean(axis=1, keepdims=True)  # [F, 1]

    # Confidence: the quietest frames only look like "noise" if they are clearly quieter than the clip.
    # A steady tone or a clip without any pause would otherwise be mistaken for noise and wiped out.
    contrast_db = 10.0 * math.log10((float(energy.mean()) + EPS) / (float(energy[quiet].mean()) + EPS))
    confidence = min(1.0, max(0.0, (contrast_db - 3.0) / 9.0))  # 0 below 3 dB, 1 from 12 dB
    info["contrast_db"], info["confidence"] = contrast_db, confidence
    if confidence <= 0.0:
        info["reason"] = "no quiet passage to learn the noise from"
        return x, info
    strength = float(strength) * confidence

    alpha = 1.0 + float(strength)
    floor = db_to_lin(-24.0 * float(strength))
    gain = np.sqrt(np.maximum(1.0 - alpha * noise / (power + EPS), 0.0))
    gain = np.maximum(gain, floor)
    gain = uniform_filter1d(gain, size=3, axis=1, mode="nearest")  # smooth over time (hop = 10 ms)
    gain = uniform_filter1d(gain, size=3, axis=0, mode="nearest")  # and over frequency

    _, y = signal.istft(spec * gain[None, :, :], fs=sr, window="hann", nperseg=n_fft,
                        noverlap=n_fft - hop, boundary=True)
    info.update(applied=True, noise_frames=n_noise, frames=frames, n_fft=n_fft,
                floor_db=-24.0 * float(strength), mean_gain_db=lin_to_db(float(np.mean(gain))))
    return fix_length(y, n), info


# --------------------------------------------------------------------------------------------------
# Peak limiter
# --------------------------------------------------------------------------------------------------

def limiter(x, sr, ceiling_db=-1.0, lookahead_ms=5.0, release_ms=80.0):
    """Look-ahead sample-peak limiter. Returns (y, max_gain_reduction_db).

    The gain reduction is computed from the loudest channel (so the stereo image is preserved), reaches
    its value *before* the peak (look-ahead) and recovers slowly (release). The output never exceeds
    `ceiling_db` (sample peak, not inter-sample true peak: leave a margin such as -1 dBFS).
    """
    ceil = db_to_lin(ceiling_db)
    peak = np.max(np.abs(x), axis=0)
    if peak.size == 0 or float(peak.max()) <= ceil:
        return x, 0.0
    need = np.where(peak > ceil, ceil / np.maximum(peak, EPS), 1.0)
    width = max(3, int(round(sr * lookahead_ms / 1000.0)) | 1)  # odd, so the windows are centred
    # min over the window, then average over the same window: the result is <= need everywhere
    smooth = uniform_filter1d(minimum_filter1d(need, size=width, mode="nearest"), size=width, mode="nearest")
    a = math.exp(-1.0 / max(1.0, release_ms / 1000.0 * sr))
    step = 1.0 - a
    out = np.empty_like(smooth)
    prev = 1.0
    for i, v in enumerate(smooth.tolist()):
        r = prev + (1.0 - prev) * step  # slow recovery towards unity gain
        prev = v if v < r else r
        out[i] = prev
    y = np.clip(x * out[None, :], -ceil, ceil)  # safety net: should be a no-op
    return y, -lin_to_db(float(out.min()))
