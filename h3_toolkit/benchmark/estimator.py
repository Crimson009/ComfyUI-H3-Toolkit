"""Pure-python cost model for MiniMax H3 generations (no ComfyUI / torch imports).

Every H3 forward pass runs one packed sequence: text tokens, condition rows
(keyframes, references) and the target audio + video rows, through 50 blocks
of dense full-sequence attention. Per-eval time is modelled as

    compute(S) = a + b*S + alpha * A(S)

where A(S) is the full-model attention time measured directly at every target
sequence length (micro-benchmark), and a, b (linear layers, fixed costs) are
fitted on small real sampling probes. A real step at the largest candidate
(ceiling probe) pins alpha and the memory ceiling.
"""

import itertools
import math

FPS = 24
AUDIO_LATENT_FPS = 40
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
CANVAS_MULTIPLE = 32
NATIVE_MAX_PIXELS = 768 * 1344
TRAINED_FRAMES = (124, 362)

GB = 1024 ** 3


def align_frame_count(n):
    n = max(5, int(n))
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frame_count):
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def frames_from_latent_t(latent_t):
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(latent_t))


def temporal_shape(frame_count):
    frame_count = align_frame_count(frame_count)
    return frame_count, video_latent_t(frame_count), round(frame_count / FPS * AUDIO_LATENT_FPS)


def frames_for_duration(seconds):
    return align_frame_count(round(seconds * FPS))


def frame_rows(latent_h, latent_w):
    # the DiT patchifies each latent frame 2x2, rounding odd sizes up
    return ((latent_h + 1) // 2) * ((latent_w + 1) // 2)


def canvas_for_megapixels(mp, aspect):
    """(width, height) multiple of 32 with ~mp megapixels at the given w/h aspect."""
    pixels = mp * 1e6
    h = math.sqrt(pixels / aspect)
    w = h * aspect
    w = max(CANVAS_MULTIPLE, round(w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    h = max(CANVAS_MULTIPLE, round(h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    return int(w), int(h)


class ConditionSummary:
    """Token footprint of a conditioning, split in fixed and canvas-dependent parts.

    keyframes: list of (latent_t, audio_t) - video rows follow the target canvas.
    ref_images: list of (latent_h, latent_w).
    ref_fixed_rows: rows of reference videos / audios (independent of the canvas).
    """

    def __init__(self, text_len, keyframes=(), ref_images=(), ref_fixed_rows=0, ref_images_follow_canvas=False):
        self.text_len = int(text_len)
        self.keyframes = list(keyframes)
        self.ref_images = list(ref_images)
        self.ref_fixed_rows = int(ref_fixed_rows)
        self.ref_images_follow_canvas = bool(ref_images_follow_canvas)

    def seq_len(self, width, height, frame_count):
        _, latent_t, audio_t = temporal_shape(frame_count)
        rows = frame_rows(height // 16, width // 16)
        n = self.text_len
        for kf_t, kf_audio_t in self.keyframes:
            n += kf_t * rows + kf_audio_t * 2
        for lh, lw in self.ref_images:
            n += rows if self.ref_images_follow_canvas else frame_rows(lh, lw)
        n += self.ref_fixed_rows
        n += audio_t * 2 + latent_t * rows
        return n

    def describe(self):
        return {
            "text_tokens": self.text_len,
            "keyframes": len(self.keyframes),
            "ref_images": len(self.ref_images),
            "ref_images_follow_canvas": self.ref_images_follow_canvas,
            "ref_video_audio_rows": self.ref_fixed_rows,
        }


def _lstsq(cols, ys):
    """Least squares on a tiny dense system (normal equations, Gauss-Jordan)."""
    k = len(cols)
    a = [[sum(ci * cj for ci, cj in zip(cols[i], cols[j])) for j in range(k)] for i in range(k)]
    b = [sum(ci * y for ci, y in zip(cols[i], ys)) for i in range(k)]
    for i in range(k):
        p = max(range(i, k), key=lambda r: abs(a[r][i]))
        if abs(a[p][i]) < 1e-300:
            return None
        a[i], a[p] = a[p], a[i]
        b[i], b[p] = b[p], b[i]
        for r in range(k):
            if r != i:
                f = a[r][i] / a[i][i]
                a[r] = [x - f * y for x, y in zip(a[r], a[i])]
                b[r] -= f * b[i]
    return [b[i] / a[i][i] for i in range(k)]


class LinearFit:
    """y = sum(c_name * fn_name(x)) with non-negative coefficients."""

    def __init__(self, coefs, basis):
        self.coefs = dict(coefs)
        self.basis = dict(basis)

    def __call__(self, x):
        return sum(c * self.basis[name](x) for name, c in self.coefs.items())

    def coef(self, name):
        return self.coefs.get(name, 0.0)

    def __repr__(self):
        return " + ".join("{:.4g}*{}".format(c, n) for n, c in self.coefs.items() if c > 0) or "0"


POLY_BASIS = {"1": lambda s: 1.0, "S": lambda s: float(s), "S^2": lambda s: float(s) ** 2}


def fit_nonneg(xs, ys, basis, conservative_at=None):
    """Best non-negative fit over every subset of `basis`.

    With few points several subsets fit (almost) exactly; then the median
    prediction at `conservative_at` wins (upper median, so ties err high).
    """
    xs = [float(x) for x in xs]
    ys = [float(y) for y in ys]
    if not xs:
        return None
    names = list(basis)
    xmax = max(xs)
    candidates = []
    for r in range(1, min(len(names), len(xs)) + 1):
        for subset in itertools.combinations(names, r):
            norms = [basis[n](xmax) or 1.0 for n in subset]
            cols = [[basis[n](x) / norm for x in xs] for n, norm in zip(subset, norms)]
            sol = _lstsq(cols, ys)
            if sol is None or any(c < 0 for c in sol):
                continue
            fit = LinearFit({n: c / norm for n, c, norm in zip(subset, sol, norms)}, basis)
            sse = sum((fit(x) - y) ** 2 for x, y in zip(xs, ys))
            candidates.append((sse, fit))
    if not candidates:
        last = names[-1]
        return LinearFit({last: max(ys) / (basis[last](xmax) or 1.0)}, basis)
    best_sse = min(c[0] for c in candidates)
    tol = best_sse * 1.05 + 1e-9 * sum(y * y for y in ys)
    good = [f for sse, f in candidates if sse <= tol]
    probe = conservative_at if conservative_at is not None else xmax
    good.sort(key=lambda f: f(probe))
    return good[len(good) // 2]


def fit_attention_curve(points):
    """Smooth A(S) through micro-benchmark points [(S, seconds)]."""
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if len(points) == 1:
        s0, t0 = points[0]
        return LinearFit({"S^2": t0 / s0 ** 2}, POLY_BASIS)
    return fit_nonneg(xs, ys, POLY_BASIS, max(xs))


ACT_SAFETY = 1.2  # margin on activation memory extrapolated beyond the largest measured size

# Offloading model. A forward whose weights + activations need more VRAM than the GPU really has cannot stay on the GPU:
# the activation working set is then moved through system RAM (Windows shared GPU memory, or the driver's paging), which
# is NOT a smooth slowdown but a cliff. Every block touches that working set again, over PCIe instead of VRAM:
#
#     extra seconds per eval = layers * activation_bytes * OFFLOAD_PASSES / host<->GPU bandwidth
#
# OFFLOAD_PASSES is calibrated on one real case: RTX 5080 (16 GB), 19.5 GB model, 15 s video. 768x1152 (needs ~13.7 GB of
# 14.5 GB free) ran in 8 min, 832x1216 (needs ~15.3 GB) took 22-24 min instead of the ~10 min predicted without
# offloading. With 50 blocks, 12.6 GB of activations and 13.1 GB/s, 2 passes gives ~96 s extra per eval = ~22 min.
# It is an estimate: report real timings of offloaded sizes so the constant can be checked on other hardware.
OFFLOAD_PASSES = 2.0
OFFLOAD_RAMP_BYTES = 0.5 * GB  # overflow at which the whole working set is considered to thrash (the cliff is steep)
DEFAULT_LAYERS = 50
DEFAULT_BANDWIDTH = 10 * GB  # bytes/s, used when the host -> GPU bandwidth was not measured

# Only the WEIGHTS can be offloaded to RAM (paged / streamed block by block). The activations of a forward are torch
# tensors that must be allocated in VRAM, some in one piece (several GB at large sizes): a size whose activations do not
# fit next to the blocks being computed fails with an out-of-memory error, however much RAM is free.
MIN_WORKING_BLOCKS = 2        # weight blocks that stay on the GPU while one is computed and the next is prefetched
VRAM_SLACK_BYTES = 0.7 * GB   # cast buffers, CUDA context growth, allocator rounding


def activation_ceiling_bytes(vram_capacity, model_bytes, layers=None):
    """Largest activation peak one forward can have on this GPU, every weight but the working blocks offloaded."""
    if not vram_capacity:
        return None
    layers = layers or DEFAULT_LAYERS
    block = model_bytes / layers if model_bytes else 0.5 * GB
    return max(0.0, vram_capacity - MIN_WORKING_BLOCKS * block - VRAM_SLACK_BYTES)


def extrapolate_power(points, s, default_exp=1.5, min_exp=1.0, max_exp=2.0):
    """Predict y(s) from measured [(S, y)], using the growth exponent between the two largest points.

    The exponent is clamped to [min_exp, max_exp] and defaults to a value between linear and quadratic
    with a single point, so extrapolations err high.
    """
    pts = sorted((x, y) for x, y in points if x > 0 and y > 0)
    if not pts:
        return None
    x1, y1 = pts[-1]
    exp = default_exp
    if len(pts) >= 2:
        x0, y0 = pts[-2]
        if x1 > x0 * 1.05:
            exp = min(max_exp, max(min_exp, math.log(y1 / y0) / math.log(x1 / x0)))
    return y1 * (s / x1) ** exp


def activation_budget_bytes(total_vram, safety_pct, model_bytes, layers=None, dynamic=True):
    """(bytes of VRAM the activations of one forward may use, bytes of weights assumed to stay resident).

    Dynamic VRAM can evict almost every weight, so only a few blocks stay resident. The legacy memory manager
    keeps far more weights on the GPU, so half of the VRAM is assumed to be taken by them.
    """
    allowed = total_vram * safety_pct / 100.0
    model_bytes = model_bytes or 0.0
    if dynamic:
        block = model_bytes / layers if (model_bytes and layers) else 0.0
        resident = min(model_bytes, 3 * block + 1.5 * GB)
    else:
        resident = min(model_bytes, 0.5 * total_vram)
    return max(0.0, allowed - resident), resident


class Probe:
    def __init__(self, width, height, frame_count, seq_len, kind="calibration"):
        self.width = width
        self.height = height
        self.frame_count = frame_count
        self.seq_len = seq_len
        self.kind = kind
        self.step_times = []
        self.first_step = None
        self.evals = None
        self.peak_bytes = None
        self.act_bytes = None
        self.aimdo_bytes = None
        self.headroom_bytes = None
        self.headroom_readback = None
        self.device_act_bytes = None
        self.ram_avail_start = None
        self.ram_avail_min = None
        self.device_peak_bytes = None
        self.shared_spill_bytes = None  # Windows: GPU memory that moved into system RAM during the probe
        self.status = "pending"
        self.error = ""
        self.single_step = None

    @property
    def step_time(self):
        if self.single_step is not None:
            return self.single_step
        if not self.step_times:
            return self.first_step
        s = sorted(self.step_times)
        return s[len(s) // 2]

    @property
    def overhead(self):
        if self.first_step is None or not self.step_times:
            return None
        return max(0.0, self.first_step - self.step_time)

    @property
    def megapixels(self):
        return self.width * self.height / 1e6

    def as_dict(self):
        return {
            "kind": self.kind, "width": self.width, "height": self.height, "frames": self.frame_count,
            "megapixels": round(self.megapixels, 3), "seq_len": self.seq_len,
            "status": self.status, "error": self.error, "evals_per_step": self.evals,
            "first_step_s": None if self.first_step is None else round(self.first_step, 3),
            "step_s": None if self.step_time is None else round(self.step_time, 3),
            "torch_peak_gb": None if self.peak_bytes is None else round(self.peak_bytes / GB, 2),
            "activation_gb": None if self.act_bytes is None else round(self.act_bytes / GB, 2),
            "device_peak_gb": None if self.device_peak_bytes is None else round(self.device_peak_bytes / GB, 2),
            "aimdo_vram_gb": None if self.aimdo_bytes is None else round(self.aimdo_bytes / GB, 2),
            "device_delta_gb": None if self.device_act_bytes is None else round(self.device_act_bytes / GB, 2),
            "ram_avail_start_gb": None if self.ram_avail_start is None else round(self.ram_avail_start / GB, 2),
            "ram_avail_min_gb": None if self.ram_avail_min is None else round(self.ram_avail_min / GB, 2),
            "shared_gpu_spill_gb": None if self.shared_spill_bytes is None else round(self.shared_spill_bytes / GB, 2),
        }


class CostModel:
    """Step time / memory / decode predictions fitted on probes + attention micro-benchmark."""

    def __init__(self, probes, steps, evals_per_step, total_vram, model_bytes=0.0, attention=None,
                 h2d_bandwidth=None, decode_s_per_mpf=None, bytes_per_token_guess=None,
                 reserve_bytes=1.5 * GB, conservative_at=None, activation_budget=None,
                 vram_capacity=None, resident_weights=0.0, layers=None):
        ok = [p for p in probes if p.status == "ok" and p.step_time]
        if not ok:
            raise ValueError("no successful benchmark probe")
        self.probes = probes
        self.ok = ok
        self.steps = steps
        self.evals = max(1.0, float(evals_per_step or 1.0))
        self.total_vram = total_vram
        self.usable_vram = max(0.0, total_vram - reserve_bytes)
        self.model_bytes = model_bytes or 0.0
        self.attention = attention
        self.h2d_bandwidth = h2d_bandwidth
        self.decode_s_per_mpf = decode_s_per_mpf
        self.activation_budget = activation_budget
        # VRAM the GPU really has for this run (free once the models are unloaded), the weights that stay resident, and
        # the number of blocks that each re-touch the activations: they drive the offloading estimate
        self.vram_capacity = vram_capacity or None
        self.resident_weights = resident_weights or 0.0
        self.layers = layers or DEFAULT_LAYERS
        self.activation_ceiling = activation_ceiling_bytes(self.vram_capacity, self.model_bytes, self.layers)
        self.max_probe_seq = max(p.seq_len for p in ok)

        calib = [p for p in ok if p.overhead is not None]
        overheads = sorted(p.overhead for p in calib[1:]) or sorted(p.overhead for p in calib) or [0.0]
        self.run_overhead = overheads[len(overheads) // 2]
        self.first_load = max(0.0, calib[0].overhead - self.run_overhead) if len(calib) > 1 else 0.0

        self._fit_compute([p.seq_len for p in ok], [p.step_time / self.evals for p in ok], conservative_at)
        self._fit_memory(probes, ok, bytes_per_token_guess, conservative_at)
        self._fit_offload(probes)

    def _fit_offload(self, probes):
        """Real offloaded probes (status "offloaded", run on purpose above the VRAM budget) replace the calibrated
        constant: [(seq_len, extra seconds per eval)] = measured eval time - what compute alone predicts."""
        pts = []
        for p in probes:
            if p.status != "offloaded" or not p.step_time:
                continue
            base = max(self.compute_fit(p.seq_len), self.stream_seconds(p.seq_len))
            pts.append((p.seq_len, max(0.0, p.step_time / self.evals - base)))
        self.offload_points = sorted(pts)
        self.offload_exponent = 1.0
        if len(pts) >= 2:
            (s_lo, e_lo), (s_hi, e_hi) = self.offload_points[0], self.offload_points[-1]
            if s_hi > s_lo * 1.05 and e_lo > 0 and e_hi > 0:
                # growth between the two real points, never below linear (errs high beyond them)
                self.offload_exponent = min(2.0, max(1.0, math.log(e_hi / e_lo) / math.log(s_hi / s_lo)))

    def _fit_compute(self, xs, ys, conservative_at):
        self.alpha = None
        self.attention_share = 0.0
        if self.attention is not None:
            shares = [self.attention(s) / y for s, y in zip(xs, ys) if y > 0]
            self.attention_share = max(shares) if shares else 0.0
            if len(xs) >= 2 and self.attention_share >= 0.7:
                # a probe where attention dominates pins its real weight
                basis = {"1": POLY_BASIS["1"], "S": POLY_BASIS["S"], "A(S)": self.attention}
                self.compute_fit = fit_nonneg(xs, ys, basis, conservative_at)
                self.alpha = self.compute_fit.coef("A(S)")
                if self.alpha > 0:
                    return
            # attention measured directly, only the linear part is fitted
            self.alpha = min(1.0, 0.95 * min(y / self.attention(s) for s, y in zip(xs, ys) if self.attention(s) > 0))
            resid = [y - self.alpha * self.attention(s) for s, y in zip(xs, ys)]
            lin = fit_nonneg(xs, resid, {"1": POLY_BASIS["1"], "S": POLY_BASIS["S"]}, conservative_at)
            coefs = dict(lin.coefs)
            coefs["A(S)"] = self.alpha
            self.compute_fit = LinearFit(coefs, {"1": POLY_BASIS["1"], "S": POLY_BASIS["S"], "A(S)": self.attention})
            return
        if len(xs) == 1:
            s0, t0 = xs[0], ys[0]
            self.compute_fit = LinearFit({"S": 0.6 * t0 / s0, "S^2": 0.4 * t0 / s0 ** 2}, POLY_BASIS)
        else:
            self.compute_fit = fit_nonneg(xs, ys, POLY_BASIS, conservative_at)

    def _fit_memory(self, probes, ok, bytes_per_token_guess, conservative_at):
        # "overflow": ran, but so much slower than predicted that VRAM spilled to shared memory
        oom = [p.seq_len for p in probes if p.status in ("oom", "overflow")]
        self.oom_seq_len = min(oom) if oom else None
        # a real out-of-memory (not a slow overflow): such sizes do not run at all, offloading cannot save them
        hard = [p.seq_len for p in probes if p.status == "oom"]
        self.hard_oom_seq_len = min(hard) if hard else None
        device_peaks = [p.device_peak_bytes for p in ok if p.device_peak_bytes]
        self.memory_saturated = any(b >= 0.9 * self.total_vram for b in device_peaks)
        # activation memory of one forward, measured per probe. Readings far below the theoretical estimate come
        # from allocators that do not report statistics (they would read as ~0): ignored, never trusted.
        self.theory_per_token = bytes_per_token_guess or 0.0
        self.act_points = sorted((p.seq_len, p.act_bytes) for p in ok
                                 if p.act_bytes and p.act_bytes >= 0.25 * self.theory_per_token * p.seq_len)
        self.memory_measured = bool(self.act_points)
        self.bytes_per_token = (self.act_points[-1][1] / self.act_points[-1][0]) if self.act_points \
            else self.theory_per_token
        self.resident_bytes = 0.0

    def activation_bytes(self, seq_len):
        """Predicted peak activation memory of one forward at `seq_len` tokens (errs high)."""
        theory = self.theory_per_token * seq_len
        if not self.act_points:
            return theory
        extrap = extrapolate_power(self.act_points, seq_len)
        if seq_len > self.act_points[-1][0]:
            extrap *= ACT_SAFETY
        return max(extrap, 0.7 * theory)

    def activations_fit_vram(self, seq_len):
        """False when the benchmark must not run this size: the activations exceed the safety ceiling, or a probe
        already ran out of memory. A real generation can still go further by offloading, so the time stays estimated."""
        if self.hard_oom_seq_len is not None and seq_len >= self.hard_oom_seq_len:
            return False
        return self.activation_ceiling is None or self.activation_bytes(seq_len) <= self.activation_ceiling

    def fits_memory(self, seq_len):
        if self.oom_seq_len is not None and seq_len >= self.oom_seq_len:
            return False
        budget = self.activation_budget if self.activation_budget is not None else self.usable_vram * 0.92
        if self.activation_ceiling is not None:
            budget = min(budget, self.activation_ceiling)
        return self.activation_bytes(seq_len) <= budget

    def stream_seconds(self, seq_len):
        """Per-eval time to stream the weights that no longer fit next to the activations."""
        if not self.h2d_bandwidth or not self.model_bytes:
            return 0.0
        room = self.usable_vram - self.activation_bytes(seq_len)
        streamed = min(self.model_bytes, max(0.0, self.model_bytes - room))
        return streamed / self.h2d_bandwidth

    def vram_need_bytes(self, seq_len):
        """Theoretical VRAM one forward wants: weights kept resident + activations (may exceed the GPU)."""
        return self.resident_weights + self.activation_bytes(seq_len)

    def offload_bytes(self, seq_len):
        """Weights that no longer fit next to the activations and are offloaded to system RAM (0 if everything fits
        or if the free VRAM is unknown). Still computed above the safety ceiling: the benchmark does not run those
        sizes, but their time is estimated from the offload probes."""
        if not self.vram_capacity:
            return 0.0
        return max(0.0, self.vram_need_bytes(seq_len) - self.vram_capacity)

    def offload_seconds(self, seq_len):
        """Extra per-eval time when the activations spill into system RAM (see OFFLOAD_PASSES)."""
        over = self.offload_bytes(seq_len)
        if over <= 0:
            return 0.0
        thrash = min(1.0, over / OFFLOAD_RAMP_BYTES)
        pts = self.offload_points
        if not pts:
            bandwidth = self.h2d_bandwidth or DEFAULT_BANDWIDTH
            return thrash * self.layers * self.activation_bytes(seq_len) * OFFLOAD_PASSES / bandwidth

        def thrash_at(s):
            return min(1.0, max(self.offload_bytes(s), 1.0) / OFFLOAD_RAMP_BYTES)

        if len(pts) == 1:
            # one real point: the extra time follows the activation memory (calibrates the number of passes)
            s0, e0 = pts[0]
            scale = self.activation_bytes(seq_len) / max(1.0, self.activation_bytes(s0))
            return e0 * scale * thrash / thrash_at(s0)
        # two real points: grow with the exponent measured between them, from the nearest real point
        s_lo, e_lo = pts[0]
        s_hi, e_hi = pts[-1]
        s0, e0 = (s_hi, e_hi) if seq_len >= s_hi else (s_lo, e_lo)
        return e0 * (seq_len / s0) ** self.offload_exponent * thrash / thrash_at(s0)

    def eval_seconds(self, seq_len, offload=False):
        # weight streaming overlaps compute (prefetch): the slower of the two bounds an eval
        t = max(self.compute_fit(seq_len), self.stream_seconds(seq_len))
        return t + self.offload_seconds(seq_len) if offload else t

    def step_seconds(self, seq_len, offload=False):
        return self.evals * self.eval_seconds(seq_len, offload)

    def decode_seconds(self, width, height, frame_count):
        if not self.decode_s_per_mpf:
            return 0.0
        return self.decode_s_per_mpf * width * height * frame_count / 1e6

    def predict(self, width, height, frame_count, seq_len, verified=False, steps=None, offload=True):
        """`offload=False` for sizes actually run without spilling (measured): no offloading penalty or flag."""
        steps = self.steps if steps is None else int(steps)
        step = self.step_seconds(seq_len, offload)
        offload_bytes = self.offload_bytes(seq_len) if offload else 0.0
        sampling = self.run_overhead + steps * step
        decode = self.decode_seconds(width, height, frame_count)
        attn = self.alpha * self.attention(seq_len) if (self.attention and self.alpha) else None
        return {
            "width": width, "height": height, "frames": frame_count,
            "megapixels": width * height / 1e6, "seq_len": seq_len,
            "step_s": step, "sampling_s": sampling, "decode_s": decode, "total_s": sampling + decode,
            "attention_share": (attn / self.compute_fit(seq_len)) if attn else None,
            "activation_gb": self.activation_bytes(seq_len) / GB,
            "fits_memory": self.fits_memory(seq_len),
            "too_big": not self.activations_fit_vram(seq_len),
            "vram_need_bytes": self.vram_need_bytes(seq_len),
            "offload": offload_bytes > 0,
            "offload_bytes": offload_bytes,
            "offload_step_s": self.evals * self.offload_seconds(seq_len) if offload_bytes > 0 else 0.0,
            "stream_bound": self.stream_seconds(seq_len) > self.compute_fit(seq_len),
            "extrapolation": seq_len / self.max_probe_seq,
            "verified": verified,
            "native": width * height <= NATIVE_MAX_PIXELS * 1.02,
        }


DEFAULT_MP_GRID = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2,
                   1.35, 1.5, 1.65, 1.8, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
# Relative step used to split the gap when the next resolution does not fit the GPU. Not a megapixel threshold:
# the gap is wherever this hardware stops (0.4 MP on a small GPU, well above 1 MP on a large one).
NEAR_LIMIT_STEP = 0.04
# After the two calibration probes, a size below this share of the safety budget is still easy: the next probe
# skips ahead, up to COMFORT_FRACTION of the budget and never more than SKIP_MAX_GROWTH times the current size.
SKIP_BELOW_FRACTION = 0.40
COMFORT_FRACTION = 0.45
SKIP_MAX_GROWTH = 2.5


def denser_canvases(aspect, lo_mp, hi_mp, step=NEAR_LIMIT_STEP):
    """32-aligned canvases strictly between lo_mp and hi_mp, about `step` apart (relative)."""
    if hi_mp <= lo_mp * 1.02:
        return []
    out, seen = [], set()
    mp = lo_mp * (1.0 + step)
    while mp < hi_mp - 1e-9:
        wh = canvas_for_megapixels(mp, aspect)
        area = wh[0] * wh[1] / 1e6
        if wh not in seen and lo_mp * 1.02 < area < hi_mp * 0.995:
            seen.add(wh)
            out.append(wh)
        mp *= (1.0 + step)
        if len(out) > 12:
            break
    return out


def climb_target_mp(current_mp, used_fraction, growth, calibrated, fitting_mp):
    """Megapixels to aim at for the next probe.

    fitting_mp: resolutions that fit this GPU, in any order. used_fraction is the last probe's predicted
    activations divided by the safety budget (0 = plenty of room, 1 = at the limit).

    Before the two multi-step calibration probes the step stays modest: the estimate is not trusted yet.
    After that, a GPU far under its budget skips the easy resolutions. Close to the budget the step shrinks
    to the next canvas, wherever that budget falls.
    """
    fitting = sorted(mp for mp in fitting_mp if mp > current_mp * 1.02)
    if not fitting:
        return None
    used = min(1.0, max(0.0, used_fraction))
    if not calibrated:
        target = current_mp * min(growth, 1.35)
    elif used < SKIP_BELOW_FRACTION:
        comfort = fitting[-1] if used <= 0.05 else current_mp * (COMFORT_FRACTION / used)
        target = min(comfort, current_mp * SKIP_MAX_GROWTH)
    elif used < 0.70:
        target = current_mp * min(growth, 1.35)
    elif used < 0.85:
        target = current_mp * 1.15
    else:
        target = current_mp * (1.0 + NEAR_LIMIT_STEP)
    under = [mp for mp in fitting if mp <= target * 1.05]
    pool = under or fitting[:1]
    return min(pool, key=lambda mp: abs(math.log(mp / target)))


def first_intermediate(aspect, lo_mp, hi_mp, feasible, step=NEAR_LIMIT_STEP):
    """First canvas between lo_mp and hi_mp for which feasible(width, height) is true, or None.

    Called when the resolution that follows a probe does not fit this GPU: the intermediates are tried in order,
    so the ladder takes one small step instead of jumping to a size the hardware cannot run.
    """
    for width, height in denser_canvases(aspect, lo_mp, hi_mp, step):
        if feasible(width, height):
            return width, height
    return None


def candidate_canvases(aspect, max_mp, min_mp=0.2, grid=DEFAULT_MP_GRID):
    seen, out = set(), []
    for mp in tuple(grid) + (max_mp,):
        if mp < min_mp - 1e-9 or mp > max_mp + 1e-9:
            continue
        wh = canvas_for_megapixels(mp, aspect)
        if wh not in seen:
            seen.add(wh)
            out.append(wh)
    return sorted(out, key=lambda wh: wh[0] * wh[1])

