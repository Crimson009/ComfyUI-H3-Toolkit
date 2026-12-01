"""ComfyUI nodes: audio enhancement for generated video soundtracks (AUDIO in -> AUDIO out)."""

import logging

import numpy as np
import torch

from . import backends
from .pipeline import FinishParams, process_ai, process_light

log = logging.getLogger("H3Toolkit.audio")

CATEGORY = "H3 Toolkit/audio"

_FINISH_TOOLTIPS = {
    "normalize_loudness": "Bring the integrated loudness (ITU-R BS.1770 LUFS) to target_lufs. -16 LUFS suits online video "
                          "(streaming platforms normalise to about -14 LUFS).",
    "target_lufs": "Loudness target. Online video: -14 to -16. Broadcast: -23.",
    "max_gain_db": "Largest gain the loudness stage may apply, up or down. Stops a very quiet clip being boosted into hiss.",
    "limiter": "Look-ahead peak limiter after the gain stage, so boosting the loudness cannot clip.",
    "ceiling_db": "Maximum sample peak after limiting. Keep about -1 dBFS to leave room for lossy encoding (AAC / MP3).",
}


def _finish_inputs(default_rate):
    rates = ["keep", "44100", "48000"]
    if default_rate != "keep":
        rates.remove(default_rate)
        rates.insert(0, default_rate)
    return {
        "normalize_loudness": ("BOOLEAN", {"default": True, "tooltip": _FINISH_TOOLTIPS["normalize_loudness"]}),
        "target_lufs": ("FLOAT", {"default": -16.0, "min": -40.0, "max": -6.0, "step": 0.5,
                                  "tooltip": _FINISH_TOOLTIPS["target_lufs"]}),
        "max_gain_db": ("FLOAT", {"default": 18.0, "min": 0.0, "max": 40.0, "step": 1.0,
                                  "tooltip": _FINISH_TOOLTIPS["max_gain_db"]}),
        "limiter": ("BOOLEAN", {"default": True, "tooltip": _FINISH_TOOLTIPS["limiter"]}),
        "ceiling_db": ("FLOAT", {"default": -1.0, "min": -12.0, "max": 0.0, "step": 0.1,
                                 "tooltip": _FINISH_TOOLTIPS["ceiling_db"]}),
        "output_sample_rate": (rates, {"default": rates[0],
                                       "tooltip": "keep = same as the input. The duration never changes, only the sample rate."}),
    }


def _finish_params(normalize_loudness, target_lufs, max_gain_db, limiter, ceiling_db, output_sample_rate):
    return FinishParams(normalize=bool(normalize_loudness), target_lufs=float(target_lufs),
                        max_gain_db=float(max_gain_db), use_limiter=bool(limiter), ceiling_db=float(ceiling_db),
                        output_sample_rate=0 if output_sample_rate == "keep" else int(output_sample_rate))


def _apply(audio, fn):
    """Run fn(waveform[C, T], sample_rate) -> (waveform, sample_rate, report) on every item of the batch."""
    wave = audio["waveform"]
    sr = int(audio["sample_rate"])
    squeeze = wave.dim() == 2
    if squeeze:
        wave = wave.unsqueeze(0)
    data = wave.detach().cpu().float().numpy()  # [B, C, T]
    outs, reports, sr_out = [], [], sr
    for i in range(data.shape[0]):
        y, sr_out, rep = fn(data[i], sr)
        outs.append(y)
        reports.append(rep if data.shape[0] == 1 else "[batch item {}]\n{}".format(i, rep))
    out = torch.from_numpy(np.stack(outs).astype(np.float32))
    if squeeze:
        out = out.squeeze(0)
    new_audio = dict(audio)
    new_audio.update(waveform=out, sample_rate=sr_out)
    report = "\n\n".join(reports)
    log.info("\n%s", report)
    return {"ui": {"text": [report]}, "result": (new_audio, report)}


class MiniMaxH3AudioEnhanceLight:
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "audio": ("AUDIO", {"tooltip": "Decoded audio, e.g. the output of VAE Decode Audio."}),
            "highpass_hz": ("FLOAT", {"default": 70.0, "min": 0.0, "max": 400.0, "step": 5.0,
                                      "tooltip": "Zero-phase high-pass that removes rumble and DC. 0 = off."}),
            "denoise": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05,
                                  "tooltip": "Strength of the spectral-gating denoiser (0 = off). It learns the noise from the "
                                             "quietest moments of the clip itself, so it suits steady hiss and hum, and works "
                                             "best when the clip has a few quiet gaps. Start low: too high sounds watery."}),
        }
        required.update(_finish_inputs("keep"))
        return {
            "required": required,
            "optional": {
                "noise_percentile": ("FLOAT", {"default": 10.0, "min": 2.0, "max": 50.0, "step": 1.0,
                                               "tooltip": "Share of the quietest frames used to learn the noise profile. "
                                                          "Lower if the clip has silences, higher if it never gets quiet."}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Cleans up a generated soundtrack without any model: high-pass, spectral-gating denoise, loudness "
                   "normalisation (LUFS) and a peak limiter. The duration is preserved, so it stays in sync with the video. "
                   "No VRAM and fast. Place it between the audio decode and the node that saves or combines the video.")

    def run(self, audio, highpass_hz, denoise, normalize_loudness, target_lufs, max_gain_db, limiter, ceiling_db,
            output_sample_rate, noise_percentile=10.0):
        fp = _finish_params(normalize_loudness, target_lufs, max_gain_db, limiter, ceiling_db, output_sample_rate)
        return _apply(audio, lambda x, sr: process_light(x, sr, float(highpass_hz), float(denoise),
                                                         float(noise_percentile), fp))


class MiniMaxH3AudioEnhanceAI:
    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "audio": ("AUDIO", {"tooltip": "Decoded audio, e.g. the output of VAE Decode Audio."}),
            "backend": (list(backends.BACKENDS), {"default": "rnnoise",
                        "tooltip": "rnnoise: tiny neural denoiser for speech, CPU, install with 'pip install pyrnnoise --no-deps'. "
                                   "deepfilternet: higher quality, needs 'pip install deepfilternet' (not available on every Python version)."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "Wet / dry mix of the neural denoiser. Lower it to keep more of the original "
                                              "ambience: these models are trained on speech and remove anything that is not."}),
            "highpass_hz": ("FLOAT", {"default": 60.0, "min": 0.0, "max": 400.0, "step": 5.0,
                                      "tooltip": "Zero-phase high-pass applied before the denoiser. 0 = off."}),
        }
        required.update(_finish_inputs("48000"))
        return {"required": required}

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Neural denoising of a generated soundtrack (RNNoise or DeepFilterNet, optional packages), then loudness "
                   "normalisation and a peak limiter. Runs at 48 kHz on the CPU, the model latency is compensated and the "
                   "duration is preserved, so it stays in sync with the video. Best for dialogue; use 'strength' to blend.")

    def run(self, audio, backend, strength, highpass_hz, normalize_loudness, target_lufs, max_gain_db, limiter,
            ceiling_db, output_sample_rate):
        fp = _finish_params(normalize_loudness, target_lufs, max_gain_db, limiter, ceiling_db, output_sample_rate)
        return _apply(audio, lambda x, sr: process_ai(x, sr, backend, float(strength), float(highpass_hz), fp))


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3AudioEnhanceLight": MiniMaxH3AudioEnhanceLight,
    "MiniMaxH3AudioEnhanceAI": MiniMaxH3AudioEnhanceAI,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3AudioEnhanceLight": "MiniMax H3 Audio Enhance (Light)",
    "MiniMaxH3AudioEnhanceAI": "MiniMax H3 Audio Enhance (AI)",
}
