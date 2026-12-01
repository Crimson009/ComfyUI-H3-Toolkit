"""Optional neural denoisers for the "Audio Enhance (AI)" node.

Each backend takes float32 audio [channels, samples] at BACKEND_SR (48 kHz) and returns audio of
exactly the same shape, aligned with the input (any model latency is compensated here).

Backends are imported lazily so that the toolkit loads without any of them installed.
"""

import importlib.util
import logging
import os
import threading

import numpy as np

log = logging.getLogger("H3Toolkit.audio")

BACKEND_SR = 48000
BACKENDS = ("rnnoise", "deepfilternet")

# measured with the pyrnnoise 0.4.6 library on speech: the denoised signal lags the input by 2 frames
RNNOISE_DELAY_FRAMES = 2

_lock = threading.Lock()
_cache = {}


class BackendUnavailable(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------------
# RNNoise (tiny recurrent network, runs on the CPU, a few times faster than real time) - best on speech
# --------------------------------------------------------------------------------------------------

def _load_rnnoise():
    """Load pyrnnoise's low-level `rnnoise.py` straight from its file.

    The package's __init__ pulls in audiolab / matplotlib, which this node does not need, so
    `pip install pyrnnoise --no-deps` is enough.
    """
    with _lock:
        if "rnnoise" in _cache:
            return _cache["rnnoise"]
        spec = importlib.util.find_spec("pyrnnoise")
        locations = list(spec.submodule_search_locations or []) if spec else []
        path = next((os.path.join(p, "rnnoise.py") for p in locations
                     if os.path.isfile(os.path.join(p, "rnnoise.py"))), None)
        if path is None:
            raise BackendUnavailable(
                "Backend 'rnnoise' needs the pyrnnoise package. Install it in ComfyUI's Python with:\n"
                "    python -m pip install pyrnnoise --no-deps\n"
                "(--no-deps avoids installing audiolab / matplotlib, which are not used here).")
        mod_spec = importlib.util.spec_from_file_location("_h3_pyrnnoise_lowlevel", path)
        module = importlib.util.module_from_spec(mod_spec)
        try:
            mod_spec.loader.exec_module(module)
        except Exception as e:  # missing DLL / unsupported OS
            raise BackendUnavailable("Backend 'rnnoise': pyrnnoise is installed but its library could not be "
                                     "loaded: {}".format(e)) from e
        _cache["rnnoise"] = module
        return module


def rnnoise_denoise(x):
    import ctypes

    m = _load_rnnoise()
    frame = int(m.FRAME_SIZE)
    delay = RNNOISE_DELAY_FRAMES * frame
    n = x.shape[-1]
    total = -(-(n + delay) // frame) * frame  # input + flush of the model's latency, in whole frames
    out = np.zeros(x.shape, dtype=np.float32)
    for c in range(x.shape[0]):
        sig = np.zeros(total, dtype=np.float32)
        sig[:n] = np.clip(x[c], -1.0, 1.0) * 32768.0  # RNNoise works on int16-scaled floats
        res = np.empty(total, dtype=np.float32)
        state = m.create()
        try:
            for i in range(0, total, frame):
                buf = np.ascontiguousarray(sig[i:i + frame])
                ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                m.lib.rnnoise_process_frame(state, ptr, ptr)
                res[i:i + frame] = buf
        finally:
            m.destroy(state)
        out[c] = res[delay:delay + n] / 32768.0
    return out


# --------------------------------------------------------------------------------------------------
# DeepFilterNet (higher quality, needs `pip install deepfilternet`, Python <= 3.12 at the time of writing)
# --------------------------------------------------------------------------------------------------

def _load_deepfilternet():
    with _lock:
        if "deepfilternet" in _cache:
            return _cache["deepfilternet"]
        try:
            from df.enhance import enhance, init_df
        except Exception as e:
            raise BackendUnavailable(
                "Backend 'deepfilternet' needs the deepfilternet package ('pip install deepfilternet'). "
                "It has no prebuilt wheel for every Python version (none for 3.13 when this was written); "
                "use the 'rnnoise' backend if it cannot be installed. Import error: {}".format(e)) from e
        model, state, _ = init_df()
        _cache["deepfilternet"] = (enhance, model, state)
        return _cache["deepfilternet"]


def deepfilternet_denoise(x):
    import torch

    enhance, model, state = _load_deepfilternet()
    if int(state.sr()) != BACKEND_SR:
        raise BackendUnavailable("deepfilternet model runs at {} Hz, expected {}".format(state.sr(), BACKEND_SR))
    out = np.empty_like(x, dtype=np.float32)
    for c in range(x.shape[0]):
        t = torch.from_numpy(np.ascontiguousarray(x[c], dtype=np.float32))[None, :]
        y = enhance(model, state, t, pad=True)  # pad=True compensates the model's delay
        y = y.detach().cpu().numpy().reshape(-1)
        out[c, :min(len(y), x.shape[-1])] = y[:x.shape[-1]]
        if len(y) < x.shape[-1]:
            out[c, len(y):] = 0.0
    return out


_DENOISERS = {"rnnoise": rnnoise_denoise, "deepfilternet": deepfilternet_denoise}


def denoise(backend, x):
    """Run `backend` on float32 audio [channels, samples] at BACKEND_SR."""
    if backend not in _DENOISERS:
        raise BackendUnavailable("Unknown backend '{}'. Available: {}".format(backend, ", ".join(BACKENDS)))
    return _DENOISERS[backend](x)
