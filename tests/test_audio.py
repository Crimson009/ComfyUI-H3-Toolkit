"""Tests for the audio category. Run from the project root with:  python -m unittest discover -s tests -v

They only need numpy + scipy (+ torch for the node tests). No ComfyUI is required.

Optional real-model test: set H3_TEST_SPEECH_WAV to a speech WAV file and install pyrnnoise
(`pip install pyrnnoise --no-deps`, or point H3_TEST_PYRNNOISE_PATH to a folder containing the
`pyrnnoise` package) to check the RNNoise backend end to end.
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from h3_toolkit.audio import backends, dsp, pipeline  # noqa: E402
from h3_toolkit.audio.loudness import integrated_lufs  # noqa: E402

try:
    import torch  # noqa: E402
except Exception:  # pragma: no cover
    torch = None

RNG = np.random.default_rng(1234)


def sine(freq, seconds, sr, level_db=-20.0, channels=2):
    t = np.arange(int(seconds * sr)) / sr
    return np.tile(dsp.db_to_lin(level_db) * np.sin(2 * np.pi * freq * t), (channels, 1))


def speech_like(seconds, sr, noise_db=-45.0, channels=2, level=0.25):
    """Harmonic bursts with a wandering pitch, separated by 0.35 s gaps, plus white noise.
    Returns (noisy, clean, burst_mask)."""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    f0 = 130 + 40 * np.sin(2 * np.pi * 0.9 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voiced = sum(np.sin(k * phase) / k for k in range(1, 14))
    mask = (np.mod(t, 0.9) < 0.55).astype(float)
    # smooth the edges of the bursts
    k = int(0.02 * sr)
    mask = np.convolve(mask, np.ones(k) / k, mode="same")
    clean = level * voiced * mask
    clean = np.tile(clean, (channels, 1))
    noise = dsp.db_to_lin(noise_db) * RNG.standard_normal((channels, n))
    return clean + noise, clean, mask


def rms_db(x):
    return 20 * math.log10(float(np.sqrt(np.mean(np.square(x)))) + 1e-12)


class LoudnessTests(unittest.TestCase):
    def test_reference_sine_ebu_tech_3341(self):
        # a stereo 997 Hz sine at -23 dBFS peak measures -23.0 LUFS
        for sr in (48000, 44100, 24000):
            self.assertAlmostEqual(integrated_lufs(sine(997, 20, sr, -23.0), sr), -23.0, delta=0.15, msg=str(sr))

    def test_gain_is_linear_in_db(self):
        a = integrated_lufs(sine(500, 10, 48000, -30.0), 48000)
        b = integrated_lufs(sine(500, 10, 48000, -24.0), 48000)
        self.assertAlmostEqual(b - a, 6.0, delta=0.02)

    def test_silence_and_short_clips(self):
        self.assertEqual(integrated_lufs(np.zeros((2, 48000)), 48000), float("-inf"))
        self.assertTrue(math.isfinite(integrated_lufs(sine(997, 0.2, 48000, -20.0), 48000)))


class DspTests(unittest.TestCase):
    def test_highpass_attenuates_rumble_keeps_voice_band_and_phase(self):
        sr = 48000
        rumble = dsp.highpass(sine(20, 3, sr, -10.0), sr, 80.0)[:, sr // 2: -sr // 2]
        self.assertLess(rms_db(rumble), rms_db(sine(20, 3, sr, -10.0)) - 30.0)
        tone = sine(1000, 3, sr, -10.0)
        out = dsp.highpass(tone, sr, 80.0)
        self.assertEqual(out.shape, tone.shape)
        mid = slice(sr // 2, -sr // 2)
        self.assertAlmostEqual(rms_db(out[:, mid]), rms_db(tone[:, mid]), delta=0.1)
        self.assertLess(float(np.max(np.abs(out[:, mid] - tone[:, mid]))), 0.01)  # zero phase: no shift

    def test_highpass_short_clip_and_off(self):
        short = RNG.standard_normal((1, 40))
        self.assertEqual(dsp.highpass(short, 48000, 70.0).shape, short.shape)
        self.assertIs(dsp.highpass(short, 48000, 0.0), short)

    def test_resample_exact_length_and_frequency(self):
        for n, a, b in ((100001, 22050, 48000), (48000, 48000, 44100), (777, 24000, 48000), (44101, 44100, 16000)):
            y = dsp.resample(RNG.standard_normal((2, n)), a, b)
            self.assertEqual(y.shape, (2, int(round(n * b / a))), msg=(n, a, b))
        y = dsp.resample(sine(1000, 1, 22050, -6.0, 1), 22050, 48000)[0]
        spectrum = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        self.assertAlmostEqual(np.argmax(spectrum) * 48000 / len(y), 1000.0, delta=2.0)

    def test_limiter_never_exceeds_ceiling(self):
        sr = 48000
        loud = sine(110, 2, sr, 6.0)  # +6 dBFS sine
        loud[:, 30000:30100] *= 3.0   # and a spike
        y, reduction = dsp.limiter(loud, sr, -1.0)
        self.assertLessEqual(float(np.max(np.abs(y))), dsp.db_to_lin(-1.0) + 1e-9)
        self.assertGreater(reduction, 6.0)
        self.assertEqual(y.shape, loud.shape)

    def test_limiter_is_transparent_below_ceiling(self):
        quiet = sine(220, 1, 48000, -12.0)
        y, reduction = dsp.limiter(quiet, 48000, -1.0)
        self.assertIs(y, quiet)
        self.assertEqual(reduction, 0.0)

    def test_limiter_keeps_stereo_balance(self):
        sr = 48000
        x = sine(200, 1, sr, 3.0)
        x[1] *= 0.5
        y, _ = dsp.limiter(x, sr, -1.0)
        ratio = np.abs(y[1][2000:-2000]).max() / np.abs(y[0][2000:-2000]).max()
        self.assertAlmostEqual(ratio, 0.5, delta=0.02)

    def test_denoise_reduces_noise_and_keeps_speech(self):
        sr = 48000
        noisy, clean, mask = speech_like(6.0, sr, noise_db=-45.0)
        out, info = dsp.spectral_denoise(noisy, sr, strength=0.7)
        self.assertTrue(info["applied"])
        self.assertEqual(out.shape, noisy.shape)
        gaps = mask < 0.001
        gaps[: sr // 4] = gaps[-sr // 4:] = False
        self.assertLess(rms_db(out[:, gaps]), rms_db(noisy[:, gaps]) - 8.0)
        bursts = mask > 0.999
        self.assertAlmostEqual(rms_db(out[:, bursts]), rms_db(noisy[:, bursts]), delta=1.5)

    def test_denoise_off_and_stereo_link(self):
        sr = 48000
        noisy, _, _ = speech_like(3.0, sr)
        self.assertIs(dsp.spectral_denoise(noisy, sr, 0.0)[0], noisy)
        left_only = noisy.copy()
        left_only[1] = left_only[0]
        out, _ = dsp.spectral_denoise(left_only, sr, 0.5)
        self.assertLess(float(np.max(np.abs(out[0] - out[1]))), 1e-9)  # identical channels stay identical

    def test_denoise_continuous_signal_is_not_wiped_out(self):
        # no silence at all: the result must still be a usable signal, not heavily attenuated
        sr = 48000
        x = sine(300, 4, sr, -20.0) + 0.001 * RNG.standard_normal((2, 4 * sr))
        out, info = dsp.spectral_denoise(x, sr, 0.5)
        self.assertFalse(info["applied"])  # no quiet passage: nothing to learn the noise from
        self.assertGreater(rms_db(out), rms_db(x) - 3.0)

    def test_denoise_confidence_grows_with_contrast(self):
        sr = 48000
        noisy, _, _ = speech_like(6.0, sr, noise_db=-45.0)
        _, info = dsp.spectral_denoise(noisy, sr, 0.7)
        self.assertEqual(info["confidence"], 1.0)


class PipelineTests(unittest.TestCase):
    def test_light_preserves_duration_and_hits_targets(self):
        sr = 24000
        noisy, _, _ = speech_like(5.0, sr, noise_db=-50.0, level=0.03)  # quiet clip
        fp = pipeline.FinishParams(target_lufs=-16.0, ceiling_db=-1.0)
        y, sr_out, report = pipeline.process_light(noisy, sr, 70.0, 0.4, 10.0, fp)
        self.assertEqual((sr_out, y.shape), (sr, noisy.shape))
        self.assertEqual(y.dtype, np.float32)
        self.assertLessEqual(dsp.peak_db(y), -1.0 + 0.01)
        self.assertAlmostEqual(integrated_lufs(y, sr_out), -16.0, delta=0.7)
        self.assertIn("Loudness", report)

    def test_light_resample_changes_rate_not_duration(self):
        sr = 22050
        x = sine(440, 3, sr, -20.0)
        y, sr_out, _ = pipeline.process_light(x, sr, 0.0, 0.0, 10.0, pipeline.FinishParams(output_sample_rate=48000))
        self.assertEqual(sr_out, 48000)
        self.assertEqual(y.shape[-1], int(round(x.shape[-1] * 48000 / sr)))
        self.assertAlmostEqual(y.shape[-1] / sr_out, x.shape[-1] / sr, delta=1.0 / sr)

    def test_light_all_off_is_identity(self):
        x = sine(440, 2, 48000, -20.0).astype(np.float32)
        fp = pipeline.FinishParams(normalize=False, use_limiter=False)
        y, _, _ = pipeline.process_light(x, 48000, 0.0, 0.0, 10.0, fp)
        np.testing.assert_allclose(y, x, atol=1e-7)

    def test_gain_is_capped_and_silence_is_not_boosted(self):
        x = sine(440, 3, 48000, -60.0)  # -60 dBFS: about -63 LUFS, treated as silence
        y, _, report = pipeline.process_light(x, 48000, 0.0, 0.0, 10.0, pipeline.FinishParams())
        np.testing.assert_allclose(y, x, atol=1e-7)
        self.assertIn("too quiet", report)
        quiet = sine(440, 3, 48000, -45.0)  # about -48 LUFS: boost capped at 18 dB, not 32
        y2, _, report2 = pipeline.process_light(quiet, 48000, 0.0, 0.0, 10.0, pipeline.FinishParams(max_gain_db=18.0))
        self.assertAlmostEqual(rms_db(y2) - rms_db(quiet), 18.0, delta=0.1)
        self.assertIn("capped", report2)

    def test_silent_audio_returned_unchanged(self):
        z = np.zeros((2, 4800))
        y, sr_out, report = pipeline.process_light(z, 48000, 70.0, 0.5, 10.0, pipeline.FinishParams())
        self.assertEqual((y.shape, sr_out), (z.shape, 48000))
        self.assertIn("silent", report)

    def test_ai_pipeline_with_fake_backend(self):
        calls = []

        def fake(x):
            calls.append(x.shape)
            return (x * 0.5).astype(np.float32)

        original = backends._DENOISERS["rnnoise"]
        backends._DENOISERS["rnnoise"] = fake
        try:
            sr = 22050
            x = sine(440, 2, sr, -20.0)
            fp = pipeline.FinishParams(normalize=False, use_limiter=False, output_sample_rate=48000)
            y, sr_out, report = pipeline.process_ai(x, sr, "rnnoise", 1.0, 0.0, fp)
            self.assertEqual(calls, [(2, 96000)])  # the backend saw 48 kHz audio
            self.assertEqual((sr_out, y.shape[-1]), (48000, 96000))
            self.assertAlmostEqual(rms_db(y), rms_db(x) - 6.02, delta=0.1)
            half, _, _ = pipeline.process_ai(x, sr, "rnnoise", 0.5, 0.0, fp)  # 50 % wet -> -2.5 dB
            self.assertAlmostEqual(rms_db(half), rms_db(x) - 2.5, delta=0.1)
            keep, sr_keep, _ = pipeline.process_ai(x, sr, "rnnoise", 1.0, 0.0, pipeline.FinishParams(
                normalize=False, use_limiter=False, output_sample_rate=0))
            self.assertEqual((sr_keep, keep.shape), (sr, x.shape))
        finally:
            backends._DENOISERS["rnnoise"] = original

    def test_missing_backend_gives_actionable_error(self):
        if backends.importlib.util.find_spec("pyrnnoise") is not None:
            self.skipTest("pyrnnoise is installed")
        backends._cache.pop("rnnoise", None)
        with self.assertRaises(backends.BackendUnavailable) as ctx:
            pipeline.process_ai(sine(440, 1, 48000), 48000, "rnnoise", 1.0, 0.0, pipeline.FinishParams())
        self.assertIn("pip install pyrnnoise --no-deps", str(ctx.exception))
        with self.assertRaises(backends.BackendUnavailable):
            backends.denoise("nope", np.zeros((1, 10), np.float32))


class DeepFilterNetGlueTests(unittest.TestCase):
    """The real package has no wheel for every Python version, so this only checks our glue code
    against a stand-in with the same API (init_df / enhance)."""

    def test_glue_with_stand_in_package(self):
        import types

        class State:
            def sr(self):
                return 48000

        def init_df():
            return "model", State(), "suffix"

        def enhance(model, state, audio, pad=True):
            self.assertEqual(model, "model")
            self.assertEqual(tuple(audio.shape)[0], 1)  # one channel at a time
            return audio * 0.25

        df_mod, enhance_mod = types.ModuleType("df"), types.ModuleType("df.enhance")
        enhance_mod.init_df, enhance_mod.enhance = init_df, enhance
        df_mod.enhance = enhance_mod
        saved = {k: sys.modules.get(k) for k in ("df", "df.enhance")}
        sys.modules.update({"df": df_mod, "df.enhance": enhance_mod})
        backends._cache.pop("deepfilternet", None)
        try:
            x = sine(440, 1, 48000, -10.0).astype(np.float32)
            y = backends.denoise("deepfilternet", x)
            self.assertEqual(y.shape, x.shape)
            np.testing.assert_allclose(y, x * 0.25, atol=1e-6)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            backends._cache.pop("deepfilternet", None)


class RNNoiseRealTests(unittest.TestCase):
    """Needs pyrnnoise installed and H3_TEST_SPEECH_WAV pointing to a speech WAV."""

    def setUp(self):
        path = os.environ.get("H3_TEST_SPEECH_WAV")
        if not path or not os.path.isfile(path):
            self.skipTest("H3_TEST_SPEECH_WAV not set")
        extra = os.environ.get("H3_TEST_PYRNNOISE_PATH")  # folder that contains the pyrnnoise package
        if extra and extra not in sys.path:
            sys.path.insert(0, extra)
        try:
            backends._load_rnnoise()
        except backends.BackendUnavailable as e:
            self.skipTest(str(e))
        from scipy.io import wavfile
        sr, data = wavfile.read(path)
        data = data.astype(np.float64) / (32768.0 if data.dtype == np.int16 else 1.0)
        data = dsp.resample(data[None, :], sr, 48000)
        data = np.pad(data, ((0, 0), (24000, 24000)))
        self.clean = data * (0.3 / np.abs(data).max())

    def test_alignment_and_noise_reduction(self):
        noisy = self.clean + 0.01 * RNG.standard_normal(self.clean.shape)
        out = backends.rnnoise_denoise(noisy.astype(np.float32))
        self.assertEqual(out.shape, noisy.shape)
        a, b = 30000, self.clean.shape[-1] - 30000
        ref, got = self.clean[0, a:b], out[0, a:b].astype(np.float64)
        corr_by_lag = {lag: float(np.dot(ref, np.roll(got, -lag)) / math.sqrt(np.dot(ref, ref) * np.dot(got, got)))
                       for lag in range(-6, 7)}
        best_lag = max(corr_by_lag, key=corr_by_lag.get)
        self.assertLessEqual(abs(best_lag), 2, msg="delay not compensated: {}".format(best_lag))
        self.assertGreater(corr_by_lag[best_lag], 0.9)
        self.assertLess(rms_db(out[0, :20000]), rms_db(noisy[0, :20000]) - 15.0)  # leading noise-only part


@unittest.skipIf(torch is None, "torch not installed")
class NodeTests(unittest.TestCase):
    def setUp(self):
        from h3_toolkit.audio import nodes
        self.nodes = nodes

    def test_light_node_batch_shapes_and_sample_rate(self):
        node = self.nodes.MiniMaxH3AudioEnhanceLight()
        wave = torch.from_numpy(speech_like(3.0, 24000, noise_db=-50.0, level=0.05)[0]).float()[None].repeat(2, 1, 1)
        res = node.run({"waveform": wave, "sample_rate": 24000, "extra": "kept"}, 70.0, 0.3, True, -16.0, 18.0, True, -1.0,
                       "48000")
        out, report = res["result"]
        self.assertEqual(out["sample_rate"], 48000)
        self.assertEqual(tuple(out["waveform"].shape), (2, 2, 144000))
        self.assertEqual(out["extra"], "kept")
        self.assertEqual(out["waveform"].dtype, torch.float32)
        self.assertEqual(res["ui"]["text"], [report])
        self.assertIn("batch item 1", report)

    def test_light_node_accepts_2d_waveform(self):
        node = self.nodes.MiniMaxH3AudioEnhanceLight()
        wave = torch.from_numpy(sine(440, 1, 48000, -20.0)).float()
        out = node.run({"waveform": wave, "sample_rate": 48000}, 70.0, 0.0, True, -16.0, 18.0, True, -1.0, "keep")["result"][0]
        self.assertEqual(tuple(out["waveform"].shape), (2, 48000))

    def test_input_types_are_valid(self):
        for cls in self.nodes.NODE_CLASS_MAPPINGS.values():
            spec = cls.INPUT_TYPES()
            for group in spec.values():
                for name, entry in group.items():
                    kind = entry[0]
                    self.assertTrue(isinstance(kind, (str, list)), msg=name)
                    if isinstance(kind, list):
                        self.assertIn(entry[1]["default"], kind, msg=name)
            self.assertEqual(len(cls.RETURN_TYPES), len(cls.RETURN_NAMES))

    def test_aggregator_loads_audio_even_if_another_category_fails(self):
        import h3_toolkit
        with self.assertLogs("H3Toolkit", level="ERROR") if _comfy_missing() else _null_context():
            classes, names = h3_toolkit.load_nodes()
        self.assertIn("MiniMaxH3AudioEnhanceLight", classes)
        self.assertIn("MiniMaxH3AudioEnhanceAI", classes)
        self.assertEqual(set(classes), set(names))


def _comfy_missing():
    import importlib.util
    return importlib.util.find_spec("comfy") is None


class _null_context:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    unittest.main()
