"""Enhancement pipelines (NumPy only): `process_light` (no model) and `process_ai` (neural denoiser).

Both take audio shaped [channels, samples] and return (audio_float32, sample_rate, report_text).
The duration is preserved: the output has exactly round(samples * sr_out / sr_in) samples, so the
sound stays in sync with the video.
"""

import math
import time
from dataclasses import dataclass

import numpy as np

from . import backends, dsp
from .loudness import integrated_lufs

# below this the signal is considered silence / hiss and is never boosted
SILENCE_LUFS = -55.0


@dataclass
class FinishParams:
    """Last stages shared by both pipelines: loudness, peak limiter, output sample rate."""
    normalize: bool = True
    target_lufs: float = -16.0
    max_gain_db: float = 18.0
    use_limiter: bool = True
    ceiling_db: float = -1.0
    output_sample_rate: int = 0  # 0 = same as the input


def _fmt_db(v):
    return "-inf" if not math.isfinite(v) else "{:.1f}".format(v)


def _normalize(x, sr, fp, lines):
    lufs = integrated_lufs(x, sr)
    if not math.isfinite(lufs) or lufs < SILENCE_LUFS:
        lines.append("Loudness: {} LUFS, too quiet to be normalized (treated as silence), skipped".format(_fmt_db(lufs)))
        return x
    wanted = fp.target_lufs - lufs
    gain = max(-fp.max_gain_db, min(fp.max_gain_db, wanted))
    note = "" if gain == wanted else " (capped by max_gain_db, wanted {:+.1f} dB)".format(wanted)
    lines.append("Loudness: {:.1f} LUFS -> gain {:+.1f} dB toward {:.1f} LUFS{}".format(lufs, gain, fp.target_lufs, note))
    return x * dsp.db_to_lin(gain)


def _limit(x, sr, fp, lines):
    if not fp.use_limiter:
        return x
    y, reduction = dsp.limiter(x, sr, fp.ceiling_db)
    lines.append("Limiter: ceiling {:.1f} dBFS, max gain reduction {:.1f} dB".format(fp.ceiling_db, reduction))
    return y


def _finish(x, sr, fp, lines):
    if fp.normalize:
        x = _normalize(x, sr, fp, lines)
    return _limit(x, sr, fp, lines)


def _summary(x_in, sr_in, x_out, sr_out, lines, t0):
    n_clip = int(np.count_nonzero(np.abs(x_out) > 1.0))
    if n_clip:
        lines.append("WARNING: {} samples above 0 dBFS (will clip when encoded). Enable the limiter or lower the target.".format(n_clip))
    lines.append("Result: {:.1f} LUFS, peak {} dBFS | before: {} LUFS, peak {} dBFS".format(
        integrated_lufs(x_out, sr_out), _fmt_db(dsp.peak_db(x_out)),
        _fmt_db(integrated_lufs(x_in, sr_in)), _fmt_db(dsp.peak_db(x_in))))
    lines.append("Duration: {:.3f} s -> {:.3f} s ({} -> {} samples @ {} -> {} Hz) in {:.1f} s".format(
        x_in.shape[-1] / sr_in, x_out.shape[-1] / sr_out, x_in.shape[-1], x_out.shape[-1], sr_in, sr_out,
        time.perf_counter() - t0))


def _silent(x, sr):
    out = np.asarray(x, dtype=np.float32)
    return out, sr, "Audio is silent or empty: returned unchanged."


def process_light(x, sr, highpass_hz, denoise, noise_percentile, fp):
    """High-pass -> spectral-gating denoise -> loudness -> limiter -> resample. No model, no VRAM."""
    t0 = time.perf_counter()
    x_in = np.asarray(x, dtype=np.float64)
    if x_in.size == 0 or float(np.max(np.abs(x_in))) <= 0.0:
        return _silent(x, sr)
    lines = ["Audio Enhance (Light)"]
    y = x_in
    if highpass_hz > 0:
        y = dsp.highpass(y, sr, highpass_hz)
        lines.append("High-pass: {:.0f} Hz, zero-phase".format(highpass_hz))
    if denoise > 0:
        y, info = dsp.spectral_denoise(y, sr, denoise, noise_percentile)
        if info["applied"]:
            lines.append("Denoise: strength {:.2f} (noise profile confidence {:.0%}), learnt from the {} quietest of "
                         "{} frames, max attenuation {:.0f} dB, mean gain {:.1f} dB".format(
                             denoise, info["confidence"], info["noise_frames"], info["frames"], -info["floor_db"],
                             info["mean_gain_db"]))
        else:
            lines.append("Denoise: skipped ({})".format(info.get("reason", "clip too short")))
    y = _finish(y, sr, fp, lines)
    sr_out = fp.output_sample_rate or sr
    y = dsp.resample(y, sr, sr_out)
    if sr_out != sr:
        lines.append("Resampled to {} Hz".format(sr_out))
    y = dsp.fix_length(y, int(round(x_in.shape[-1] * sr_out / sr))).astype(np.float32)
    _summary(x_in, sr, y, sr_out, lines, t0)
    return y, sr_out, "\n".join(lines)


def process_ai(x, sr, backend, strength, highpass_hz, fp):
    """High-pass -> resample to 48 kHz -> neural denoiser -> dry/wet mix -> loudness -> limiter -> resample."""
    t0 = time.perf_counter()
    x_in = np.asarray(x, dtype=np.float64)
    if x_in.size == 0 or float(np.max(np.abs(x_in))) <= 0.0:
        return _silent(x, sr)
    lines = ["Audio Enhance (AI): backend {}".format(backend)]
    y = x_in
    if highpass_hz > 0:
        y = dsp.highpass(y, sr, highpass_hz)
        lines.append("High-pass: {:.0f} Hz, zero-phase".format(highpass_hz))
    dry = dsp.resample(y, sr, backends.BACKEND_SR)
    if strength > 0:
        wet = backends.denoise(backend, dry.astype(np.float32)).astype(np.float64)
        y = wet if strength >= 1.0 else strength * wet + (1.0 - strength) * dry
        lines.append("Neural denoise at {} Hz, wet mix {:.0f} %, model delay compensated".format(
            backends.BACKEND_SR, strength * 100))
    else:
        y = dry
        lines.append("Neural denoise: skipped (strength 0)")
    y = _finish(y, backends.BACKEND_SR, fp, lines)
    sr_out = fp.output_sample_rate or sr
    y = dsp.resample(y, backends.BACKEND_SR, sr_out)
    if sr_out != backends.BACKEND_SR:
        lines.append("Resampled to {} Hz".format(sr_out))
    y = dsp.fix_length(y, int(round(x_in.shape[-1] * sr_out / sr))).astype(np.float32)
    _summary(x_in, sr, y, sr_out, lines, t0)
    return y, sr_out, "\n".join(lines)
