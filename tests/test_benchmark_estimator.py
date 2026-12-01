"""Unit tests for the pure-python offloading model of the resolution benchmark (no ComfyUI / torch needed)."""

import importlib.util
import os
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_EST = os.path.join(_HERE, "..", "h3_toolkit", "benchmark", "estimator.py")
_spec = importlib.util.spec_from_file_location("h3_estimator", _EST)
est = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(est)

GB = est.GB


def probe(width, height, seq, step, status="ok", peak_gb=13.5):
    p = est.Probe(width, height, 362, seq)
    p.status = status
    p.step_times = [step, step] if status == "ok" else []
    p.first_step = step
    p.single_step = step if status != "ok" else None
    p.evals = 1
    p.device_peak_bytes = peak_gb * GB
    return p


def make_cost(extra=()):
    # shape of the real RTX 5080 run: 19.5 GB model, 14.5 GB free, 2.7 GB resident weights, 50 blocks
    base = [probe(736, 1088, 86998, 47), probe(768, 1152, 95854, 56)]
    return est.CostModel(base + list(extra), 8, 1, 15.9 * GB, 19.5 * GB, None, 13.1 * GB, None,
                         11.0 * GB / 95854, vram_capacity=14.5 * GB, resident_weights=2.7 * GB, layers=50,
                         activation_budget=12.4 * GB)


class OffloadModelTest(unittest.TestCase):
    def test_fitting_size_has_no_offload(self):
        cost = make_cost()
        p = cost.predict(768, 1152, 362, 95854)
        self.assertFalse(p["offload"])
        self.assertEqual(p["offload_bytes"], 0.0)

    def test_overflow_size_is_offloaded_and_slower(self):
        cost = make_cost()
        p = cost.predict(832, 1216, 362, 109000)
        self.assertTrue(p["offload"])
        self.assertGreater(p["offload_bytes"], 0.0)
        no_offload = cost.predict(832, 1216, 362, 109000, offload=False)
        self.assertGreater(p["total_s"], no_offload["total_s"])

    def test_measured_offloaded_probe_calibrates_the_penalty(self):
        real = probe(832, 1216, 109000, 150, status="offloaded", peak_gb=15.9)
        calibrated = make_cost([real])
        self.assertEqual(len(calibrated.offload_points), 1)
        # at the measured size, the calibrated model reproduces the measured step (base + calibrated penalty)
        at_point = calibrated.predict(832, 1216, 362, 109000, offload=True)["step_s"]
        self.assertAlmostEqual(at_point, 150.0, delta=0.5)
        # larger sizes spill more and must be predicted slower than the measured one
        larger = calibrated.predict(960, 1408, 362, 137000, offload=True)["step_s"]
        self.assertGreater(larger, at_point)

    def test_two_real_points_never_grow_below_linear(self):
        cost = make_cost([probe(832, 1216, 109000, 150, status="offloaded"),
                          probe(960, 1408, 137000, 330, status="offloaded")])
        self.assertGreaterEqual(cost.offload_exponent, 1.0)
        self.assertLessEqual(cost.offload_exponent, 2.0)

    def test_offloaded_probe_never_enters_compute_fit(self):
        clean = make_cost()
        with_offload = make_cost([probe(832, 1216, 109000, 900, status="offloaded")])
        # the slow offloaded step must not change the compute calibration of the in-VRAM sizes
        self.assertAlmostEqual(clean.predict(768, 1152, 362, 95854, offload=False)["step_s"],
                               with_offload.predict(768, 1152, 362, 95854, offload=False)["step_s"], places=6)


if __name__ == "__main__":
    unittest.main()
