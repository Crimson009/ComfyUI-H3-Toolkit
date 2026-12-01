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
        # a slightly larger size offloads more weights and must be predicted slower than the measured one
        larger = calibrated.predict(848, 1232, 362, 112000, offload=True)
        self.assertTrue(larger["offload"])
        self.assertGreater(larger["step_s"], at_point)

    def test_above_the_ceiling_is_not_run_but_still_estimated(self):
        # 960x1408: ~15.7 GB of activations, above the ~13 GB safety ceiling. The benchmark does not run it,
        # but the time keeps the offloading penalty so a real generation above the probes can be estimated.
        cost = make_cost()
        p = cost.predict(960, 1408, 362, 137000)
        near = cost.predict(832, 1216, 362, 109000)
        self.assertTrue(p["too_big"])
        self.assertFalse(p["fits_memory"])
        self.assertFalse(near["too_big"])
        self.assertTrue(p["offload"])
        self.assertGreater(p["offload_bytes"], near["offload_bytes"])
        self.assertGreater(p["total_s"], near["total_s"])

    def test_two_offload_probes_extrapolate_above_the_ceiling(self):
        cost = make_cost([probe(832, 1216, 109000, 150, status="offloaded"),
                          probe(848, 1232, 112000, 220, status="offloaded")])
        above = cost.predict(960, 1408, 362, 137000)
        near = cost.predict(848, 1232, 362, 112000)
        self.assertTrue(above["too_big"])
        self.assertGreater(above["step_s"], near["step_s"])
        self.assertGreater(above["step_s"], 220.0)

    def test_easy_resolutions_are_skipped_only_after_calibration(self):
        # Activations proportional to megapixels, budget full at 2 MP. The grid is the low end of a 0.2-2 MP sweep.
        grid = [0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.50, 1.60, 1.80, 2.00]
        early = est.climb_target_mp(0.25, 0.25 / 2.0, 1.6, False, grid)
        skipped = est.climb_target_mp(0.25, 0.125, 1.6, True, grid)
        near = est.climb_target_mp(1.50, 0.75, 1.6, True, grid)
        self.assertLess(early, 0.40)          # not calibrated yet: small step, the estimate is not trusted
        self.assertGreaterEqual(skipped, 0.50)
        self.assertLessEqual(skipped, 0.25 * est.SKIP_MAX_GROWTH)  # margin: skip, but not a leap to the top
        self.assertGreater(near, 1.50)
        self.assertLessEqual(near, 1.80)      # close to the budget: no skip

    def test_intermediate_follows_the_gpu_limit_at_any_resolution(self):
        # The same rule at two limits: a small GPU that stops near 0.55 MP, and a large one near 1.45 MP.
        aspect = 16 / 9

        def under(limit):
            return lambda w, h: w * h / 1e6 <= limit

        small = est.first_intermediate(aspect, 0.50, 0.62, under(0.55))
        large = est.first_intermediate(aspect, 1.35, 1.55, under(1.45))
        self.assertIsNotNone(small)
        self.assertIsNotNone(large)
        self.assertTrue(0.50 < small[0] * small[1] / 1e6 <= 0.55)
        self.assertTrue(1.35 < large[0] * large[1] / 1e6 <= 1.45)
        # nothing fits between the last probe and the following resolution: no intermediate to run
        self.assertIsNone(est.first_intermediate(aspect, 0.50, 0.62, under(0.50)))

    def test_activation_ceiling_leaves_room_for_working_blocks(self):
        ceiling = est.activation_ceiling_bytes(14.5 * GB, 19.5 * GB, 50)
        self.assertLess(ceiling, 14.5 * GB - 2 * 19.5 * GB / 50)
        self.assertIsNone(est.activation_ceiling_bytes(None, 19.5 * GB, 50))

    def test_two_real_points_never_grow_below_linear(self):
        cost = make_cost([probe(800, 1184, 100000, 120, status="offloaded"),
                          probe(848, 1232, 112000, 330, status="offloaded")])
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
