import gc
import json
import logging
import math
import os
import platform
import random
import time

import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils

from . import attention_bench
from . import estimator as est
from . import hardware as hw

log = logging.getLogger("H3Toolkit.benchmark")

FRAME_RESCALE = 5.0 / 3.0

# megapixel growth between ladder probes, timed steps (+1 warm step) on the first two probes
RAM_RESERVE_GB = 4.0  # never let a probe or the next size take free system RAM below this (or 10% of total RAM)

PRECISION = {
    "quick": (2.0, 1),
    "standard": (1.6, 2),
    "thorough": (1.35, 3),
}
SCOUT_MP = 0.12
MIN_SCOUT_MP = 0.03
MAX_PROBES = 12
CLIFF_RATIO = 1.75
OFFLOAD_PROBES = 2            # allow_offload: at most this many single-step probes above the memory guard
OFFLOAD_NEXT_STEP = 1.03      # allow_offload: the second probe is the next canvas, not a big jump past the ceiling
OFFLOAD_BAR_MAX = 40  # longest bar drawn for a size that offloads to RAM
SPILL_NOTE_GB = 0.5  # GPU memory moved into system RAM during a probe, from this size, is reported as a spill

# The report is Markdown with a few Unicode symbols; the Windows console of ComfyUI may not encode them.
_CONSOLE_MAP = str.maketrans({"\u2588": "#", "\u2591": ".", "\u2248": "~", "\u2020": "(1)", "\u2190": "<-"})


def _console_text(text):
    return text.translate(_CONSOLE_MAP)


def _fmt_s(seconds):
    if seconds is None:
        return "n/a"
    if seconds < 90:
        return "{:.0f} s".format(seconds)
    if seconds < 3600:
        return "{:.0f} min".format(seconds / 60)
    return "{:.0f} h {:02.0f}".format(seconds // 3600, (seconds % 3600) / 60)


def _split_latent(latent):
    samples = latent["samples"]
    if not getattr(samples, "is_nested", False) or len(samples.tensors) != 2 or samples.tensors[0].ndim != 5 \
            or samples.tensors[0].shape[1] != 24:
        raise ValueError("H3 benchmark expects the MiniMax H3 AV latent (output of MiniMax H3 Reference/Image to Video)")
    video = samples.tensors[0]
    return video.shape[2], video.shape[3], video.shape[4]


def _summarize_conditioning(positive, target_lh, target_lw, ref_image_scaling):
    tensor, d = positive[0][0], positive[0][1]
    text_len = tensor.shape[1]
    keyframes = []
    for kf in d.get("minimax_keyframes", []) or []:
        vt = kf["latent"].shape[2] if kf.get("latent") is not None else 0
        at = kf["audio_latent"].shape[-1] if kf.get("audio_latent") is not None else 0
        keyframes.append((vt, at))
    ref_images, fixed = [], 0
    for blk in d.get("minimax_refs", []) or []:
        kind = blk.get("kind")
        if kind == "image":
            ref_images.append((blk["latent_h"], blk["latent_w"]))
        elif kind in ("video", "video_audio"):
            fixed += blk.get("ref_audio_t", 0) * 2 + blk["latent_t"] * est.frame_rows(blk["latent_h"], blk["latent_w"])
        elif kind == "audio":
            fixed += blk.get("ref_audio_t", 0) * 2
    if ref_image_scaling == "match":
        follow = True
    elif ref_image_scaling == "fixed":
        follow = False
    else:
        target_area = target_lh * target_lw
        follow = bool(ref_images) and all(abs(h * w - target_area) / target_area < 0.2 for h, w in ref_images)
    return est.ConditionSummary(text_len, keyframes, ref_images, fixed, follow)


def _probe_conditioning(cond, width, height, frame_count, orig_frame_count):
    """Same conditioning, keyframe latents resized to the probe canvas and re-anchored in time."""
    _, _, audio_t = est.temporal_shape(frame_count)
    out = []
    for tensor, d in cond:
        d = d.copy()
        kfs = d.get("minimax_keyframes")
        if kfs:
            new = []
            for kf in kfs:
                kf = dict(kf)
                guide_frames = 1
                lat = kf.get("latent")
                if lat is not None:
                    kf["latent"] = F.interpolate(lat.float(), size=(lat.shape[2], height // 16, width // 16),
                                                 mode="nearest").to(lat.dtype)
                    guide_frames = est.frames_from_latent_t(lat.shape[2]) if lat.shape[2] > 1 else 1
                idx = kf.get("resolved_frame_index", 0)
                if orig_frame_count > 1 and frame_count != orig_frame_count:
                    idx = round(idx * (frame_count - 1) / (orig_frame_count - 1))
                idx = max(0, min(idx, frame_count - guide_frames))
                kf["resolved_frame_index"] = idx
                alat = kf.get("audio_latent")
                if alat is not None:
                    max_rt = math.floor(audio_t - FRAME_RESCALE * idx)
                    if max_rt < 1:
                        kf.pop("audio_latent")
                    elif alat.shape[-1] > max_rt:
                        kf["audio_latent"] = alat[..., :max_rt].clone()
                new.append(kf)
            d["minimax_keyframes"] = new
        out.append([tensor, d])
    return out


def _empty_latent(width, height, frame_count):
    _, latent_t, audio_t = est.temporal_shape(frame_count)
    dev = mm.intermediate_device()
    video = torch.zeros([1, 24, latent_t, height // 16, width // 16], device=dev)
    audio = torch.zeros([1, 32, 2, audio_t], device=dev)
    return comfy.nested_tensor.NestedTensor((video, audio))


def _counting_clone(model, counter):
    """Clone of the model that counts batch items per diffusion-model call (cfg, multi-eval samplers)."""
    m = model.clone()
    previous = m.model_options.get("model_function_wrapper")

    def wrapper(apply_model, args):
        counter["items"] += max(1, len(args.get("cond_or_uncond") or [1]))
        # memory the forward needs on top of what is already allocated (weights, cached tensors)
        base = hw.allocated_now()
        dev_before = hw.device_used()
        hw.reset_peak()
        if previous is not None:
            out = previous(apply_model, args)
        else:
            out = apply_model(args["input"], args["timestep"], **args["c"])
        peak = hw.peak_allocated()
        dev_after = hw.device_used()
        if base is not None and peak is not None:
            counter["act"] = max(counter.get("act", 0.0), peak - base)
            counter["peak_abs"] = max(counter.get("peak_abs", 0.0), peak)
        if dev_before is not None and dev_after is not None:
            counter["dev_delta"] = max(counter.get("dev_delta", 0.0), dev_after - dev_before)
        return out

    m.set_model_unet_function_wrapper(wrapper)
    return m


def _model_file_name(model):
    """File name of the diffusion model, from the loader path ComfyUI keeps on the patcher (None if it is not kept)."""
    try:
        path = model.cached_patcher_init[1][0]
    except Exception:
        return None
    return os.path.basename(path) if isinstance(path, str) else None


def _sampler_label(sampler):
    """Readable name of a SAMPLER object (KSAMPLER wraps a `sample_<name>` function)."""
    fn = getattr(sampler, "sampler_function", None)
    name = getattr(fn, "__name__", None) or type(sampler).__name__
    return name[7:] if name.startswith("sample_") else name


class _ProbeRunner:
    def __init__(self, model, positive, negative, cfg, sampler, sigmas, seed, orig_frame_count):
        self.counter = {"items": 0, "act": 0.0, "peak_abs": 0.0, "dev_delta": 0.0}
        self.model = _counting_clone(model, self.counter)
        self.positive = positive
        self.negative = negative
        self.cfg = cfg
        self.sampler = sampler
        self.sigmas = sigmas
        self.steps = int(sigmas.shape[-1]) - 1
        self.seed = seed
        self.orig_frame_count = orig_frame_count
        self.last_samples = None
        self.bytes_per_token = 0.0  # set by run(): theoretical activation bytes per token
        self.headroom_cap = 0.0     # set by run(): never ask dynamic VRAM to keep more than this free

    def run(self, probe, run_steps, pbar=None, run_overhead=None):
        # Start every probe from the same state: unload this model (and its clones only) so that the weights are
        # paged in again during the forward, under the headroom requested below. Without this, the weights left
        # resident by the previous probe are never evicted, and the run depends on the history of the session.
        try:
            mm.unload_model_and_clones(self.model, unload_additional_models=False)
        except Exception as e:
            log.warning("H3 benchmark: could not unload the model before a probe: %s", e)
        pos = _probe_conditioning(self.positive, probe.width, probe.height, probe.frame_count, self.orig_frame_count)
        neg = _probe_conditioning(self.negative, probe.width, probe.height, probe.frame_count, self.orig_frame_count)
        latent = _empty_latent(probe.width, probe.height, probe.frame_count)
        noise = comfy.sample.prepare_noise(latent, self.seed)
        stamps = []
        device_peak = [0.0]
        ram_start = hw.ram_available_bytes()
        ram_min = [ram_start]

        def callback(step, x0, x, total_steps):
            hw.synchronize()
            stamps.append(time.perf_counter())
            used = hw.device_used()
            if used:
                device_peak[0] = max(device_peak[0], used)
            ram = hw.ram_available_bytes()
            if ram is not None and (ram_min[0] is None or ram < ram_min[0]):
                ram_min[0] = ram
            if pbar is not None:
                pbar.update(1)

        mm.soft_empty_cache()
        hw.reset_peak()
        # baseline of the Windows shared GPU memory counter, read before the timed part of the probe
        shared_monitor = hw.SharedMemoryMonitor().begin()
        self.counter["items"] = 0
        self.counter["act"] = 0.0
        self.counter["peak_abs"] = 0.0
        self.counter["dev_delta"] = 0.0
        run_steps = min(self.steps, run_steps)
        # Dynamic VRAM pages weights in and out, but torch allocations are never refused: without headroom a large
        # activation tensor can fail next to pages that were not evicted yet. Keep the predicted need free, like
        # ComfyUI's --reserve-vram would, and restore the previous value afterwards.
        need = None
        if self.bytes_per_token and self.headroom_cap:
            need = min(self.headroom_cap, self.bytes_per_token * probe.seq_len * 1.1 + 0.5 * est.GB)
        probe.headroom_bytes = need
        prev_headroom = hw.set_dynamic_headroom(need) if need else None
        probe.headroom_readback = hw.get_dynamic_headroom() if need else None
        t0 = time.perf_counter()
        try:
            # same path as SamplerCustom / SamplerCustomAdvanced; only the first run_steps steps are run
            samples = comfy.sample.sample_custom(
                self.model, noise, self.cfg, self.sampler, self.sigmas[:run_steps + 1], pos, neg, latent,
                callback=callback, disable_pbar=True, seed=self.seed)
        except mm.InterruptProcessingException:
            raise
        except Exception as e:
            probe.status = "oom" if hw.is_oom(e) else "error"
            probe.error = "{}: {}".format(type(e).__name__, str(e)[:160])
            log.warning("H3 benchmark probe %dx%d failed: %s", probe.width, probe.height, probe.error)
            self.last_samples = None
            mm.soft_empty_cache(True)
            return probe
        finally:
            probe.shared_spill_bytes = shared_monitor.end()
            if prev_headroom is not None:
                hw.set_dynamic_headroom(prev_headroom)
        hw.synchronize()
        probe.peak_bytes = self.counter["peak_abs"] or hw.peak_allocated()
        probe.act_bytes = self.counter["act"] or None
        probe.aimdo_bytes = hw.aimdo_vram_bytes()
        probe.device_act_bytes = self.counter["dev_delta"] or None
        probe.ram_avail_start = ram_start
        probe.ram_avail_min = ram_min[0]
        probe.device_peak_bytes = device_peak[0] or None
        if not stamps:
            stamps.append(time.perf_counter())
        probe.first_step = stamps[0] - t0
        probe.step_times = [b - a for a, b in zip(stamps, stamps[1:])]
        probe.evals = self.counter["items"] / max(1, len(stamps))
        if not probe.step_times and run_overhead is not None:
            # single-step probe: remove the per-run overhead measured on the calibration probes
            probe.single_step = max(0.5 * probe.first_step, probe.first_step - run_overhead)
        probe.status = "ok"
        self.last_samples = samples
        return probe


def _time_decode(vae, samples, width, height):
    """Seconds per megapixel-frame of VAE decode, measured after a warm-up decode."""
    video = samples.unbind()[0] if getattr(samples, "is_nested", False) else samples
    try:
        vae.decode(video[:, :, :min(7, video.shape[2])])
        hw.synchronize()
        t0 = time.perf_counter()
        images = vae.decode(video)
        hw.synchronize()
        dt = time.perf_counter() - t0
        frames = images.shape[0] * (images.shape[1] if images.ndim == 5 else 1)
        del images
        return dt / (width * height * frames / 1e6)
    except mm.InterruptProcessingException:
        raise
    except Exception as e:
        log.warning("H3 benchmark VAE decode timing failed: %s", e)
        return None
    finally:
        mm.soft_empty_cache()


class MiniMaxH3HardwareInfo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "measure_bandwidth": ("BOOLEAN", {"default": True, "tooltip": "Measure RAM->GPU copy speed (what weight offloading is bound by)."}),
            },
            "optional": {"model": ("MODEL",)},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("hardware_info",)
    FUNCTION = "run"
    OUTPUT_NODE = True  # runs on its own, no preview node needed
    CATEGORY = "H3 Toolkit/benchmark"
    DESCRIPTION = "GPU / VRAM / RAM / attention backend summary of the machine running ComfyUI."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, measure_bandwidth, model=None):
        info = hw.collect(model)
        if measure_bandwidth:
            info["h2d_bandwidth"] = hw.measure_h2d_bandwidth()
        text = hw.format_info(info)
        log.info("\n%s", text)
        return {"ui": {"text": [text]}, "result": (text,)}


class MiniMaxH3ResolutionBenchmark:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The exact model the generation uses (after LoRAs / ModelSamplingMiniMaxH3 / patches)."}),
                "positive": ("CONDITIONING", {"tooltip": "Positive output of MiniMax H3 Reference to Video / Image to Video (prompt + refs + keyframes)."}),
                "latent": ("LATENT", {"tooltip": "Latent output of the same node: gives the aspect ratio and default duration."}),
                "target_duration_s": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 60.0, "step": 0.5,
                                                "tooltip": "Video duration to plan for. 0 = use the latent's length."}),
                "sampler": ("SAMPLER", {"tooltip": "SAMPLER of your real generation (e.g. KSamplerSelect output)."}),
                "sigmas": ("SIGMAS", {"tooltip": "SIGMAS of your real generation (e.g. BasicScheduler output). Their count gives the "
                                                 "number of steps (sigmas - 1), so a turbo LoRA's 6 or 8 steps is picked up automatically."}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1,
                                  "tooltip": "CFG of the real generation. Anything other than 1.0 doubles the cost per step."}),
                "min_mp": ("FLOAT", {"default": 0.2, "min": 0.05, "max": 8.0, "step": 0.05,
                                     "tooltip": "Smallest resolution worth considering (megapixels). The ladder tests from here up; "
                                                "a tiny scout probe still runs first to gauge the GPU."}),
                "max_mp": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 8.0, "step": 0.05,
                                     "tooltip": "Largest resolution worth considering (megapixels). H3 native canvas is ~1.03 MP."}),
                "precision": (list(PRECISION.keys()), {"default": "standard",
                              "tooltip": "Ladder granularity. quick: x2 MP per probe | standard: x1.6 | thorough: x1.35 and more timed steps."}),
                "step_max_duration": ("FLOAT", {"default": 300.0, "min": 10.0, "max": 3600.0, "step": 10.0,
                                      "tooltip": "Longest single sampling step a probe may run (seconds). Larger sizes stay predicted, not measured."}),
                "benchmark_max_duration": ("FLOAT", {"default": 900.0, "min": 60.0, "max": 14400.0, "step": 60.0,
                                           "tooltip": "Total time the benchmark may spend probing (seconds). The ladder stops before exceeding it."}),
                "ref_image_scaling": (["auto", "match", "fixed"], {"default": "auto",
                                      "tooltip": "How reference images scale with the canvas: 'match' (ref_image_size=match), 'fixed' (ref_image_size=max), or auto-detect."}),
                "max_vram_pct": ("INT", {"default": 95, "min": 50, "max": 95, "step": 1,
                                 "tooltip": "How far the benchmark may climb (50-95). A resolution is not run when its predicted "
                                            "activations, plus the weights that must stay on the GPU, would pass this percentage of "
                                            "your VRAM. Lower it to stop sooner. It does not cap the VRAM of a probe that does run."}),
                "allow_offload": ("BOOLEAN", {"default": True,
                                  "tooltip": "When the memory limit is reached, still run up to 2 single-step probes above it, where "
                                             "weights are offloaded to system RAM (enough free RAM, time left in the budget, and the "
                                             "activations predicted to fit in VRAM). Gives real offloading timings instead of an "
                                             "estimate. RISK: the activation estimate can be wrong; an out-of-memory error during "
                                             "such a probe may crash ComfyUI."}),
            },
            "optional": {
                "negative": ("CONDITIONING", {"tooltip": "Negative conditioning (only used when cfg != 1). Defaults to the positive, same cost."}),
                "vae": ("VAE", {"tooltip": "Video VAE: connect it to include decoding time in the estimates."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("report", "benchmark_json")
    FUNCTION = "run"
    OUTPUT_NODE = True  # runs on its own, no preview node needed
    CATEGORY = "H3 Toolkit/benchmark"
    DESCRIPTION = ("Adaptive benchmark: a tiny scout probe gauges the GPU, then real sampling probes climb from min_mp "
                   "towards max_mp and stop at the first limit (memory, step time, benchmark budget). The attention "
                   "kernel is timed at every target length, and the time of every size is predicted for a target "
                   "duration. The report lists each size with its time, VRAM and RAM.")

    def run(self, model, positive, latent, sampler, sigmas, target_duration_s, cfg, min_mp, max_mp,
            precision, step_max_duration, benchmark_max_duration, ref_image_scaling, max_vram_pct=95,
            allow_offload=True, negative=None, vae=None):
        t_start = time.perf_counter()
        if min_mp > max_mp:
            min_mp, max_mp = max_mp, min_mp

        # sampler and sigmas come from the real generation's nodes; steps = number of sigmas - 1
        if not torch.is_tensor(sigmas):
            sigmas = torch.as_tensor(sigmas, dtype=torch.float32)
        if sigmas.shape[-1] < 2:
            raise ValueError("H3 benchmark: the SIGMAS input needs at least 2 values (1 step).")
        steps = int(sigmas.shape[-1]) - 1
        sampler_label = _sampler_label(sampler)
        sigma_label = "{:.3g} -> {:.3g}".format(float(sigmas[0]), float(sigmas[-1]))
        seed = random.randrange(1, 2 ** 32)  # noise values do not change the timings
        lat_t, lat_h, lat_w = _split_latent(latent)
        width0, height0 = lat_w * 16, lat_h * 16
        aspect = width0 / height0
        orig_frames = est.frames_from_latent_t(lat_t)
        frames = est.frames_for_duration(target_duration_s) if target_duration_s > 0 else orig_frames
        duration = frames / est.FPS
        negative = negative if negative is not None else positive
        growth, timed_steps = PRECISION[precision]
        run_steps = min(steps, timed_steps + 1)
        budget_s = benchmark_max_duration

        summary = _summarize_conditioning(positive, lat_h, lat_w, ref_image_scaling)
        # A photo of the GPU before this benchmark changes anything: free VRAM as ComfyUI sees it, and the paged weights
        # comfy-aimdo still holds from the last run. Then every model ComfyUI holds is unloaded and the caches are
        # emptied, so each benchmark starts from the same state (a previous generation, a text encoder or a VAE left in
        # VRAM would make the memory the probes really have vary from one run to the next).
        info_before = hw.collect(model)
        aimdo_before = hw.aimdo_vram_bytes()
        try:
            mm.unload_all_models()
        except Exception as e:
            log.warning("H3 benchmark: could not unload the models before the benchmark: %s", e)
        gc.collect()
        mm.soft_empty_cache(True)
        info = hw.collect(model)
        info["vram_free_before"] = info_before.get("vram_free")
        info["aimdo_before"] = aimdo_before
        info["h2d_bandwidth"] = hw.measure_h2d_bandwidth()
        info["model_name"] = _model_file_name(model)
        total_vram = info.get("vram_total") or 0.0
        model_bytes = info.get("model_bytes") or 0.0

        # memory guard: no probe is ever run at a size predicted to exceed this activation budget
        dims0 = attention_bench.model_dims(model)
        if total_vram:
            act_budget, resident_min = est.activation_budget_bytes(
                total_vram, max_vram_pct, model_bytes, dims0[0] if dims0 else None, bool(info.get("dynamic_vram")))
        else:
            act_budget, resident_min = float("inf"), 0.0
        # VRAM the GPU really has for this run: what is free once the models are unloaded (other applications, the
        # desktop and the driver already hold the rest). A forward that needs more than this spills into system RAM.
        vram_capacity = info.get("vram_free") or (0.95 * total_vram if total_vram else None)
        # RAM guard: free system RAM must stay above this (weights, pinned buffers and any VRAM spill live there)
        ram_total_b = info.get("ram_total") or 0.0
        ram_reserve = max(RAM_RESERVE_GB * est.GB, 0.1 * ram_total_b)

        canvases = est.candidate_canvases(aspect, max_mp, min_mp=min_mp)
        if not canvases:
            canvases = [est.canvas_for_megapixels(max_mp, aspect)]
        seq = lambda wh: summary.seq_len(wh[0], wh[1], frames)
        native_wh = est.canvas_for_megapixels(est.NATIVE_MAX_PIXELS / 1e6, aspect)
        conservative_at = seq(native_wh)

        pbar = comfy.utils.ProgressBar(MAX_PROBES + 1)
        runner = _ProbeRunner(model, positive, negative, cfg, sampler, sigmas, seed, orig_frames)
        # Headroom asked from dynamic VRAM: up to all the free VRAM (weights are then streamed). Not capped by
        # max_vram_pct, which only decides the sizes that are run: a lower cap lets weights stay next to the
        # activations, and a probe that fits at 95% runs out of memory at 85%.
        runner.headroom_cap = vram_capacity or 0.0
        probes = []
        ladder_log = []
        state = {"cost": None, "attention": None, "decode_rate": None, "evals": 2.0 if cfg != 1.0 else 1.0}

        def elapsed():
            return time.perf_counter() - t_start

        def multi_step_needed():
            return sum(1 for p in probes if p.status == "ok" and p.step_times) < 2

        def build_cost():
            evals = sorted(p.evals for p in probes if p.status == "ok" and p.evals)
            if evals:
                state["evals"] = evals[len(evals) // 2]
            state["cost"] = est.CostModel(probes, steps, state["evals"], total_vram, model_bytes, state["attention"],
                                          info.get("h2d_bandwidth"), state["decode_rate"], bpt_guess,
                                          conservative_at=conservative_at, activation_budget=act_budget,
                                          vram_capacity=vram_capacity, resident_weights=resident_min,
                                          layers=dims0[0] if dims0 else None)
            return state["cost"]

        def ram_base_bytes():
            """Free system RAM when a probe starts (each probe unloads the model first, so this is the reference)."""
            if current is not None and current.ram_avail_start is not None:
                return current.ram_avail_start
            return hw.ram_available_bytes()

        def ram_model():
            """Predicted RAM drop of a probe, as a function of its sequence length. Every probe reloads the weights
            (a cost that does not grow with tokens) and then uses more RAM as tokens grow. The largest drop measured
            is a floor, and the slope between the smallest and the largest probe gives the growth."""
            pts = {}
            for p in probes:
                if p.status == "ok" and p.ram_avail_start is not None and p.ram_avail_min is not None:
                    pts[p.seq_len] = max(0.0, p.ram_avail_start - p.ram_avail_min)
            if not pts:
                return None
            seqs = sorted(pts)
            max_drop = max(pts.values())
            if len(seqs) < 2:
                return {"predict": lambda s: max_drop, "slope": 0.0, "max_drop": max_drop}
            s_hi = seqs[-1]
            d_hi = pts[s_hi]
            slope = max(0.0, (d_hi - pts[seqs[0]]) / max(1, s_hi - seqs[0]))
            return {"predict": lambda s: max(max_drop, d_hi + slope * max(0, s - s_hi)), "slope": slope,
                    "s_hi": s_hi, "d_hi": d_hi, "max_drop": max_drop}

        def run_probe(wh, kind):
            probe = est.Probe(wh[0], wh[1], frames, seq(wh), kind=kind)
            n = run_steps if multi_step_needed() else 1
            overhead = state["cost"].run_overhead if state["cost"] is not None else None
            log.info("H3 benchmark %s probe: %dx%d (%.2f MP), %d frames, %d tokens, %d step(s)",
                     kind, wh[0], wh[1], probe.megapixels, frames, probe.seq_len, n)
            runner.run(probe, n, None, overhead)
            probes.append(probe)
            pbar.update(1)
            return probe

        # 1. scout: smallest useful size, halved on OOM, gauges the raw power of the machine
        bpt_guess = attention_bench.activation_bytes_per_token(model, dims0)
        runner.bytes_per_token = bpt_guess
        scout_mp = min(SCOUT_MP, min_mp)
        # even the scout must be predicted to fit: shrink it before running, never run it hoping for an OOM
        while scout_mp >= MIN_SCOUT_MP and bpt_guess * seq(est.canvas_for_megapixels(scout_mp, aspect)) > act_budget:
            scout_mp /= 2
        # 0. settle and warm up. Right after ComfyUI starts, models are still being read and free RAM falls for reasons
        # outside this benchmark, and the first forward pays the one-time weight loading. The RAM guard would read both
        # as per-token growth, so wait for RAM to settle and run one untimed warm-up step at the scout size.
        waited, settled = hw.wait_for_ram_settle()
        if waited >= 1.0 or not settled:
            ladder_log.append("system RAM settle: waited {}{}".format(
                _fmt_s(waited), "" if settled else " (RAM still changing: ComfyUI may still be loading, run again when idle)"))
        if scout_mp >= MIN_SCOUT_MP:
            warm_wh = est.canvas_for_megapixels(scout_mp, aspect)
            warm = est.Probe(warm_wh[0], warm_wh[1], frames, seq(warm_wh), kind="warm-up")
            runner.run(warm, 1, None, None)  # not kept in the results
            ladder_log.append("warm-up {}x{}: step {}".format(warm_wh[0], warm_wh[1], _fmt_s(warm.step_time)))
        scout = None
        while scout_mp >= MIN_SCOUT_MP:
            scout = run_probe(est.canvas_for_megapixels(scout_mp, aspect), "scout")
            if scout.status == "ok":
                break
            if scout.status != "oom":
                raise RuntimeError("H3 benchmark: scout probe failed: {}".format(scout.error))
            scout_mp /= 2
        if scout is None or scout.status != "ok":
            raise RuntimeError("H3 benchmark: even a {:.2f} MP probe is predicted to exceed the VRAM safety budget "
                               "({:.1f} GB of activations at {:g}% of {:.0f} GB VRAM) or ran out of memory. Free VRAM "
                               "(close other apps), use a smaller quantization, or raise max_vram_pct.".format(
                                   MIN_SCOUT_MP, act_budget / est.GB, max_vram_pct, total_vram / est.GB))
        ladder_log.append("scout {}x{}: step {}".format(scout.width, scout.height, _fmt_s(scout.step_time)))
        if vae is not None and runner.last_samples is not None:
            state["decode_rate"] = _time_decode(vae, runner.last_samples, scout.width, scout.height)
        runner.last_samples = None

        # 2. attention kernel at every length the ladder and the predictions may reach
        smin, smax = scout.seq_len, max(seq(wh) for wh in canvases)
        grid = [smin * (smax / smin) ** (i / 6) for i in range(7)] if smax > smin else [smin]
        attn_points, dims = attention_bench.bench(
            model, grid + [seq(wh) for wh in canvases[::3]],
            memory_budget=None if act_budget == float("inf") else 0.5 * act_budget)
        state["attention"] = est.fit_attention_curve(attn_points)
        bpt_guess = attention_bench.activation_bytes_per_token(model, dims)
        runner.bytes_per_token = bpt_guess
        pbar.update(1)
        cost = build_cost()

        # 3. ladder: climb from min_mp, each size chosen from what was measured so far
        current = scout
        stop_reason = None
        oom_mp = None
        while True:
            if len(probes) >= MAX_PROBES:
                # the fine steps near the limit can use up the cap right at the budget: still report the memory
                # guard, so the offload probes get to run
                pending = [wh for wh in canvases if seq(wh) > current.seq_len * 1.03 and not cost.fits_memory(seq(wh))]
                if pending:
                    wh = pending[0]
                    stop_reason = ("memory guard: {}x{} is predicted to need {:.1f} GB of activations, above the {:.1f} GB "
                                   "safe budget ({:g}% of {:.0f} GB VRAM, {:.1f} GB kept resident). Stopped before an "
                                   "out-of-memory crash.").format(
                                       wh[0], wh[1], cost.activation_bytes(seq(wh)) / est.GB, act_budget / est.GB,
                                       max_vram_pct, total_vram / est.GB, resident_min / est.GB)
                else:
                    stop_reason = "probe count limit"
                break
            tested = {(p.width, p.height) for p in probes}
            bigger = [wh for wh in canvases if seq(wh) > current.seq_len * 1.03 and wh not in tested
                      and (cost.oom_seq_len is None or seq(wh) < cost.oom_seq_len)]
            if not bigger:
                if oom_mp is not None:
                    stop_reason = "memory limit located between {:.2f} and {:.2f} MP".format(current.megapixels, oom_mp)
                elif current.width * current.height >= canvases[-1][0] * canvases[-1][1]:
                    stop_reason = "reached max_mp"
                else:
                    stop_reason = "no larger candidate left"
                break
            target_mp = current.megapixels * growth
            if oom_mp is not None:
                target_mp = min(target_mp, math.sqrt(current.megapixels * oom_mp))
            # After every probe: the following grid resolution is checked against this GPU. If it fits, the climb
            # continues. If it does not, one intermediate resolution between the two is tried (about +4%), wherever
            # the limit falls. Nothing here is tied to a fixed megapixel count.
            following = bigger[0]

            def fits_gpu(wh):
                if cost.oom_seq_len is not None and seq(wh) >= cost.oom_seq_len:
                    return False
                return cost.fits_memory(seq(wh))

            safe = [wh for wh in bigger if fits_gpu(wh)]
            if not fits_gpu(following):
                gap = est.first_intermediate(
                    aspect, current.megapixels, following[0] * following[1] / 1e6,
                    lambda w, h: (w, h) not in tested and seq((w, h)) > current.seq_len * 1.03 and fits_gpu((w, h)))
                safe = [gap] if gap is not None else []
                if safe:
                    target_mp = safe[0][0] * safe[0][1] / 1e6
            elif act_budget not in (0.0, float("inf")):
                # The two first probes run several steps and calibrate the estimate. Only then does a large
                # margin allow skipping resolutions. The predicted activations are used, never the raw measured
                # ones: those read near zero with dynamic VRAM and would force a step on every grid point.
                used = cost.activation_bytes(current.seq_len) / act_budget
                aimed = est.climb_target_mp(
                    current.megapixels, used, growth, not multi_step_needed(),
                    [wh[0] * wh[1] / 1e6 for wh in safe])
                if aimed is not None:
                    target_mp = aimed
            if not safe:
                wh = bigger[0]
                stop_reason = ("memory guard: {}x{} is predicted to need {:.1f} GB of activations, above the {:.1f} GB "
                               "safe budget ({:g}% of {:.0f} GB VRAM, {:.1f} GB kept resident). Stopped before an "
                               "out-of-memory crash.").format(
                                   wh[0], wh[1], cost.activation_bytes(seq(wh)) / est.GB, act_budget / est.GB,
                                   max_vram_pct, total_vram / est.GB, resident_min / est.GB)
                break

            # RAM guard: a probe starts from the same free RAM (the model is unloaded first), and the RAM drop of a
            # probe is checked against the reserve (see ram_model)
            ram_base = ram_base_bytes()
            model_ram = ram_model()

            def ram_ok(wh):
                if ram_base is None or model_ram is None:
                    return True
                return ram_base - model_ram["predict"](seq(wh)) >= ram_reserve

            safe_ram = [wh for wh in safe if ram_ok(wh)]
            if not safe_ram:
                wh = safe[0]
                left = ram_base - model_ram["predict"](seq(wh))
                stop_reason = ("RAM guard: {}x{} would leave about {:.1f} GB of system RAM free, below the {:.1f} GB "
                               "reserve ({:.1f} GB free at probe start). Stopped before the system starts swapping.").format(
                                   wh[0], wh[1], left / est.GB, ram_reserve / est.GB, ram_base / est.GB)
                break
            safe = safe_ram

            n = run_steps if multi_step_needed() else 1
            remaining = budget_s - elapsed()

            def probe_seconds(wh):
                return cost.run_overhead + n * cost.step_seconds(seq(wh)) * 1.15

            within_step = [wh for wh in safe if cost.step_seconds(seq(wh)) <= step_max_duration]
            affordable = [wh for wh in within_step if probe_seconds(wh) <= remaining]
            if not affordable:
                if not within_step:
                    stop_reason = "next size {}x{} would need a {} step (> step_max_duration {})".format(
                        safe[0][0], safe[0][1], _fmt_s(cost.step_seconds(seq(safe[0]))), _fmt_s(step_max_duration))
                else:
                    stop_reason = "benchmark budget reached ({} spent)".format(_fmt_s(elapsed()))
                break
            nxt = min(affordable, key=lambda wh: (abs(math.log(wh[0] * wh[1] / 1e6 / target_mp)), -wh[0] * wh[1]))
            predicted = cost.step_seconds(seq(nxt))
            probe = run_probe(nxt, "ladder")
            if probe.status == "oom":
                oom_mp = probe.megapixels if oom_mp is None else min(oom_mp, probe.megapixels)
                ladder_log.append("{}x{}: OOM".format(probe.width, probe.height))
                cost = build_cost()
                continue
            if probe.status != "ok":
                ladder_log.append("{}x{}: {}".format(probe.width, probe.height, probe.error))
                stop_reason = "probe error"
                break
            ratio = probe.step_time / predicted if predicted > 0 else 1.0
            if ratio > CLIFF_RATIO and sum(1 for p in probes if p.status == "ok") >= 3:
                # treated like an OOM: excluded from the fit, the ladder bisects below it
                probe.status = "overflow"
                probe.error = "x{:.1f} slower than predicted".format(ratio)
                oom_mp = probe.megapixels if oom_mp is None else min(oom_mp, probe.megapixels)
                ladder_log.append("{}x{}: performance cliff, measured {} vs predicted {} (VRAM overflow into shared "
                                  "memory or heavy weight offloading)".format(
                                      probe.width, probe.height, _fmt_s(probe.step_time), _fmt_s(predicted)))
                cost = build_cost()
                continue
            ladder_log.append("{}x{}: predicted step {}, measured {}".format(
                probe.width, probe.height, _fmt_s(predicted), _fmt_s(probe.step_time)))
            cost = build_cost()
            current = probe

        # 3b. allow_offload: the memory guard stopped the ladder, but a size that only SPILLS into system RAM still runs
        # (slowly). If the free RAM can hold the spill and the time budget allows, run up to 2 single-step probes there:
        # real offloading timings replace the calibrated estimate. Their status is "offloaded", so they never enter the
        # compute fit (their time includes the spill penalty).
        if allow_offload and stop_reason and stop_reason.startswith("memory guard"):
            last_seq = max(p.seq_len for p in probes if p.status == "ok")
            last_mp = max(p.megapixels for p in probes if p.status == "ok")
            # the same small steps as the end of the ladder, so the second probe stays near the first instead of
            # jumping to +25% tokens (that jump is what crosses the ceiling and runs out of memory)
            pool, pool_seen = list(canvases), set(canvases)
            for wh in est.denser_canvases(aspect, last_mp, max_mp):
                if wh not in pool_seen:
                    pool.append(wh)
                    pool_seen.add(wh)
            pool.sort(key=lambda wh: wh[0] * wh[1])
            ladder_log.append("allow_offload: probing above the memory guard (spills into system RAM)")
            while sum(1 for p in probes if p.status == "offloaded") < OFFLOAD_PROBES:
                tested = {(p.width, p.height) for p in probes}
                done = [p for p in probes if p.status == "offloaded"]
                cands = [wh for wh in pool if wh not in tested and seq(wh) > last_seq * 1.03
                         and not cost.fits_memory(seq(wh))]
                if done:
                    # the next small step above the first probe, still under the safety ceiling
                    cands = [wh for wh in cands if seq(wh) >= done[0].seq_len * OFFLOAD_NEXT_STEP]
                    cands.sort(key=lambda wh: seq(wh))
                # only weights can be offloaded: a size whose activations exceed the GPU would crash, never run it
                runnable = [wh for wh in cands if cost.activations_fit_vram(seq(wh)) and cost.offload_bytes(seq(wh)) > 0]
                if cands and not runnable:
                    wh = min(cands, key=lambda c: seq(c))
                    ladder_log.append("allow_offload: {}x{} skipped, its activations (≈{:.1f} GB) exceed the ≈{:.1f} GB "
                                      "the GPU can give them: only weights can be offloaded to RAM, it would run out "
                                      "of memory".format(wh[0], wh[1], cost.activation_bytes(seq(wh)) / est.GB,
                                                         (cost.activation_ceiling or 0.0) / est.GB))
                    break
                cands = runnable
                if not cands:
                    ladder_log.append("allow_offload: no further size to probe")
                    break
                wh = cands[0]
                s = seq(wh)
                over = cost.offload_bytes(s)
                step_pred = cost.step_seconds(s, offload=True)
                base, model_ram = ram_base_bytes(), ram_model()
                if step_pred > step_max_duration:
                    ladder_log.append("allow_offload: {}x{} skipped, predicted step {} > step_max_duration {}".format(
                        wh[0], wh[1], _fmt_s(step_pred), _fmt_s(step_max_duration)))
                    break
                if cost.run_overhead + step_pred * 1.15 > budget_s - elapsed():
                    ladder_log.append("allow_offload: {}x{} skipped, predicted step {} does not fit the remaining "
                                      "benchmark budget".format(wh[0], wh[1], _fmt_s(step_pred)))
                    break
                if base is not None and model_ram is not None and base - (model_ram["predict"](s) + over) < ram_reserve:
                    ladder_log.append("allow_offload: {}x{} skipped, the spill (≈{:.1f} GB) would leave less than the "
                                      "{:.1f} GB RAM reserve".format(wh[0], wh[1], over / est.GB, ram_reserve / est.GB))
                    break
                probe = est.Probe(wh[0], wh[1], frames, s, kind="offload")
                log.info("H3 benchmark offload probe: %dx%d (%.2f MP), %d tokens, spill ≈%.1f GB, predicted step %s",
                         wh[0], wh[1], probe.megapixels, s, over / est.GB, _fmt_s(step_pred))
                runner.run(probe, 1, None, cost.run_overhead)
                probes.append(probe)
                pbar.update(1)
                if probe.status != "ok":
                    ladder_log.append("{}x{}: offload probe {} ({}): its activations did not fit in VRAM".format(
                        probe.width, probe.height, probe.status, probe.error))
                    cost = build_cost()
                    break
                probe.status = "offloaded"
                cost = build_cost()
                ladder_log.append("{}x{}: offloaded probe, predicted step {}, measured {} (spill ≈{:.1f} GB)".format(
                    probe.width, probe.height, _fmt_s(step_pred), _fmt_s(probe.step_time), over / est.GB))
                last_seq = s
        mm.soft_empty_cache()
        bench_time = elapsed()

        # RAM limit: the largest sequence whose predicted RAM drop still leaves the reserve free
        ram_seq_limit = None
        base = ram_base_bytes()
        model_ram = ram_model()
        if base is not None and model_ram is not None:
            avail = base - ram_reserve
            if model_ram["max_drop"] > avail:
                ram_seq_limit = 0.0
            elif model_ram["slope"] > 0:
                ram_seq_limit = model_ram["s_hi"] + max(0.0, avail - model_ram["d_hi"]) / model_ram["slope"]

        # 4. predictions over the user's range
        measured = [p for p in probes if p.status in ("ok", "offloaded")]
        predictions = []
        ram_base = ram_base_bytes()
        for wh in canvases:
            s = seq(wh)
            near = min(measured, key=lambda pr: abs(pr.seq_len / s - 1), default=None)
            is_measured = near is not None and abs(near.seq_len / s - 1) < 0.03
            # a size that really ran is not penalised: it ran without spilling. Any other size whose weights +
            # activations exceed the VRAM the GPU has is predicted to offload into system RAM (slower).
            # (except a real offloaded probe: it did spill, and the model is calibrated on it)
            p = cost.predict(wh[0], wh[1], frames, s, offload=not is_measured or near.status == "offloaded")
            if is_measured:
                p["too_big"] = False  # it ran
            # memory per size: what the probe showed when it was run, otherwise an estimate. VRAM estimate = weights
            # kept resident + theoretical activations (matches the measured peak where VRAM is tight), capped at what
            # the hardware has: the rest is offloaded to RAM, which is added to the RAM estimate. RAM estimate
            # from the same model the RAM guard uses.
            vram = ram = None
            p["vram_measured"] = p["ram_measured"] = False
            if is_measured:
                vram = near.device_peak_bytes
                p["vram_measured"] = vram is not None
                if near.ram_avail_start is not None and near.ram_avail_min is not None:
                    ram = max(0.0, near.ram_avail_start - near.ram_avail_min)
                    p["ram_measured"] = True
            if vram is None:
                vram = p["vram_need_bytes"]
                if p["offload"] and total_vram:
                    vram = total_vram  # offloading: the GPU is full, the overflow lives in RAM
                elif total_vram:
                    vram = min(vram, total_vram)
            if ram is None and model_ram is not None:
                ram = model_ram["predict"](s) + p["offload_bytes"]
            p["vram_bytes"] = vram
            p["ram_bytes"] = ram
            if is_measured:
                p["confidence"] = "measured"
            elif s <= cost.max_probe_seq or p["extrapolation"] <= 1.3:
                p["confidence"] = "high"
            elif attn_points and s <= attn_points[-1][0] * 1.05 and p["extrapolation"] <= 3:
                p["confidence"] = "medium"
            else:
                p["confidence"] = "low"
            # a size that was run is, by definition, within the RAM it needed
            p["ram_limited"] = (not is_measured) and ram_seq_limit is not None and s > ram_seq_limit
            if not is_measured and not p["ram_limited"] and p["offload"] and ram_base is not None and ram is not None:
                # the spilled activations also have to fit in system RAM, next to the weights
                p["ram_limited"] = ram_base - ram < ram_reserve
            if p["ram_limited"]:
                p["fits_memory"] = False
                p["offload"] = False
            predictions.append(p)
        guard = {"activation_budget_bytes": None if act_budget == float("inf") else act_budget,
                 "resident_weights_bytes": resident_min, "max_vram_pct": max_vram_pct, "total_vram_bytes": total_vram,
                 "dynamic_vram": bool(info.get("dynamic_vram")),
                 "ram_reserve_bytes": ram_reserve, "ram_available_start_bytes": info.get("ram_free"),
                 "ram_limit_tokens": ram_seq_limit, "vram_capacity_bytes": vram_capacity,
                 "activation_ceiling_bytes": cost.activation_ceiling}

        report = self._report(info, summary, cost, probes, predictions, frames, duration, aspect, steps,
                              sampler_label, sigma_label, cfg, vae is not None, attn_points,
                              dims, ladder_log, stop_reason, bench_time, (min_mp, max_mp), guard)
        log.info("\n%s", _console_text(report))

        payload = {
            "hardware": info,
            "target": {"frames": frames, "duration_s": duration, "aspect": aspect, "steps": steps, "cfg": cfg,
                       "sampler": sampler_label, "sigmas": sigma_label, "evals_per_step": cost.evals,
                       "range_mp": [min_mp, max_mp]},
            "conditioning": summary.describe(),
            "model_dims": None if dims is None else dict(zip(("layers", "heads", "head_dim", "hidden", "ffn"), dims[:5])),
            "benchmark": {"elapsed_s": bench_time, "stop_reason": stop_reason, "ladder": ladder_log},
            "memory_guard": guard,
            "probes": [p.as_dict() for p in probes],
            "attention_points": attn_points,
            "cost_model": {"compute_fit": repr(cost.compute_fit), "alpha": cost.alpha,
                           "run_overhead_s": cost.run_overhead, "first_load_s": cost.first_load,
                           "decode_s_per_mp_frame": state["decode_rate"], "bytes_per_token": cost.bytes_per_token,
                           "memory_measured": cost.memory_measured, "memory_saturated": cost.memory_saturated,
                           "oom_seq_len": cost.oom_seq_len},
            "predictions": predictions,
        }
        return {"ui": {"text": [report]},
                "result": (report, json.dumps(payload, indent=1, default=str))}

    @staticmethod
    def _report(info, summary, cost, probes, predictions, frames, duration, aspect, steps, sampler_name,
                scheduler, cfg, has_vae, attn_points, dims, ladder_log, stop_reason,
                bench_time, mp_range, guard):
        def gb(x):
            return "n/a" if x is None else "{:.1f} GB".format(x / est.GB)

        def size_of(p):
            return "{}x{}".format(p["width"], p["height"])

        def plain_stop(reason):
            r = reason or ""
            if r.startswith("memory guard"):
                return ("Memory limit reached on purpose: bigger sizes would use more VRAM than the safety budget "
                        "(max_vram_pct). They were not run: their time is estimated, including the slowdown if they "
                        "have to offload to RAM.")
            if r.startswith("RAM guard"):
                return "RAM limit reached on purpose: bigger sizes would leave too little free RAM. They were not run."
            if r.startswith("reached max_mp"):
                return "Every size up to your max_mp was tested."
            if r.startswith("benchmark budget"):
                return "Time budget reached (benchmark_max_duration). Bigger sizes were not tested."
            if r.startswith("probe count"):
                return "Maximum number of tests reached."
            if r.startswith("memory limit located"):
                return "The VRAM limit was found by an out-of-memory test. Sizes above it were not run."
            if r.startswith("next size"):
                return "The next size would need a sampling step longer than step_max_duration."
            if r.startswith("probe error"):
                return "A test failed. See the technical details below."
            if r.startswith("no larger candidate"):
                return "No bigger size is left in your range."
            return r or "n/a"

        def mem_cell(value, measured):
            """Measured value as is, estimate with an approximate sign."""
            if value is None:
                return "n/a"
            return "{:.1f} GB".format(value / est.GB) if measured else "≈{:.1f} GB".format(value / est.GB)

        # 1. Your hardware and the run, in plain words (Markdown, shown in a text preview node)
        L = ["# H3 Resolution Benchmark: your result", ""]
        model_line = "`{}`".format(info["model_name"]) if info.get("model_name") \
            else "not available (ComfyUI did not keep the file name)"
        if info.get("model_bytes"):
            model_line += " ({})".format(gb(info["model_bytes"]))
        vram_line = "{} total, {} free once the models are unloaded".format(
            gb(info.get("vram_total")), gb(info.get("vram_free")))
        if info.get("vram_free_before") is not None:
            vram_line += " (before: {} free".format(gb(info["vram_free_before"]))
            if info.get("aimdo_before"):
                vram_line += ", {} held by paged weights".format(gb(info["aimdo_before"]))
            vram_line += ")"
        L.append("- **Model:** {}".format(model_line))
        L.append("- **GPU:** {}".format(info.get("device_name", "unknown")))
        L.append("- **VRAM:** {}".format(vram_line))
        L.append("- **RAM:** {} total, {} free at start".format(gb(info.get("ram_total")), gb(info.get("ram_free"))))
        L.append("- **Video:** {:.0f} s ({} frames at 24 fps), {} steps".format(duration, frames, steps))
        L.append("- **Test took:** {}".format(_fmt_s(bench_time)))

        L.append("")

        # 2. Speed and memory by resolution: the main table, one row per size
        L.append("## Speed and memory by resolution for a {:.0f} s video ({} steps)".format(duration, steps))
        L.append("")
        L.append("`measured` = run on your GPU. `estimated` = predicted from the measured sizes (≈). `█` bars: sizes "
                 "that fit in VRAM. `░` bars: predicted sizes that were not run (long bars are cut). Sizes that need "
                 "more than your VRAM offload to RAM: the GPU is then full (`GB (full)`) and the time includes the "
                 "offloading penalty.")
        L.append("")
        L.append("| Resolution | MP | Time | Speed | VRAM | RAM | Status |")
        L.append("|---|---:|---:|---|---:|---:|---|")
        # bar scale from the sizes that stay in VRAM: offloaded sizes can take hours and would flatten every other bar
        top = max([p["total_s"] for p in predictions if not p.get("offload") and not p.get("too_big")]
                  or [p["total_s"] for p in predictions] or [1.0])
        spilled = {(p.width, p.height) for p in probes
                   if p.status == "ok" and p.shared_spill_bytes and p.shared_spill_bytes >= SPILL_NOTE_GB * est.GB}
        for p in predictions:
            vram_txt = mem_cell(p.get("vram_bytes"), p.get("vram_measured"))
            ram_txt = mem_cell(p.get("ram_bytes"), p.get("ram_measured"))
            if p.get("too_big") and not p.get("ram_limited"):
                # safety stop only: a real generation can go further by offloading, so the time, VRAM and RAM stay
                # estimated from the offload probes (or from the calibrated model when none ran)
                n_bar = max(1, min(OFFLOAD_BAR_MAX, int(round(22 * p["total_s"] / top))))
                bar = "░" * n_bar
                time_txt = "≈" + _fmt_s(p["total_s"])
                if p.get("offload"):
                    vram_txt += " (full)"
                status = "not run (safety), ≈{:.1f} GB offloaded to RAM".format(p["offload_bytes"] / est.GB)
            elif p.get("offload"):
                n_bar = max(1, min(OFFLOAD_BAR_MAX, int(round(22 * p["total_s"] / top))))
                if p["confidence"] == "measured":
                    bar = "█" * n_bar
                    time_txt = _fmt_s(p["total_s"])
                    status = "measured, ≈{:.1f} GB offloaded to RAM".format(p["offload_bytes"] / est.GB)
                else:
                    vram_txt += " (full)"
                    bar = "░" * n_bar
                    time_txt = "≈" + _fmt_s(p["total_s"])
                    status = "not run: ≈{:.1f} GB offloaded to RAM".format(p["offload_bytes"] / est.GB)
            elif p["fits_memory"] and not p["ram_limited"]:
                bar = "█" * max(1, int(round(22 * p["total_s"] / top)))
                time_txt = _fmt_s(p["total_s"])
                status = "measured" if p["confidence"] == "measured" else "estimated"
                if (p["width"], p["height"]) in spilled:
                    status += ", part in RAM"
            else:
                bar = "░" * max(1, int(round(22 * p["total_s"] / top)))
                time_txt = "≈" + _fmt_s(p["total_s"])
                status = "not run (RAM)" if p["ram_limited"] else "not run (VRAM)"
            if not p["native"]:
                status += " †"
            L.append("| {} | {:.2f} | {} | {} | {} | {} | {} |".format(
                size_of(p), p["megapixels"], time_txt, bar, vram_txt, ram_txt, status))
        L.append("")
        L.append("- **VRAM**: highest GPU memory in use during the test. A high value at small sizes is normal: the GPU "
                 "keeps as many weights as fit. `≈` (size not run): weights kept resident plus estimated activations "
                 "(theory, conservative), never above your GPU's VRAM: `(full)` means the size needs more than the GPU "
                 "has and the overflow goes to RAM.")
        L.append("- **RAM**: system RAM taken during the test, or `≈` a prediction for sizes not run (for an offloaded "
                 "size, it includes the memory that no longer fits in VRAM).")
        if any(not p["native"] for p in predictions):
            L.append("- † above the H3 native size (≈1.03 MP): quality is not guaranteed.")

        # 3. Why the test stopped, in plain words
        L.append("")
        L.append("## Why the test stopped")
        L.append("")
        L.append(plain_stop(stop_reason))
        if any(p.status == "offloaded" for p in probes):
            L.append("")
            L.append("`allow_offload` was on: {} single-step probe(s) were then run above that limit, spilling into "
                     "system RAM, to measure the offloading slowdown.".format(
                         sum(1 for p in probes if p.status == "offloaded")))
        elif any(p.kind == "offload" for p in probes):
            L.append("")
            L.append("`allow_offload` was on, but the probe above the limit ran out of memory: its activations did not "
                     "fit in VRAM (see the Ladder lines).")

        # 5. What to know
        L.append("")
        L.append("## What to know")
        L.append("")
        L.append("- Not counted in the times: text and reference encoding, loading models from disk.")
        if not has_vae:
            L.append("- No VAE connected: video decoding time is not counted.")
        if any(p["confidence"] in ("medium", "low") for p in predictions):
            L.append("- `estimated` sizes were not run: raise `benchmark_max_duration` or narrow `min_mp` - `max_mp` to "
                     "test them.")
        if not (est.TRAINED_FRAMES[0] <= frames <= est.TRAINED_FRAMES[1]):
            L.append("- {} frames is outside the trained range (about 124-362 frames, 5-15 s).".format(frames))
        if not cost.memory_measured:
            L.append("- The memory guard uses the theoretical estimate (conservative), not a measurement. It lowers the "
                     "risk of an out-of-memory crash but cannot rule it out: lower `max_vram_pct` if you still run out "
                     "of memory.")
        headrooms = [p.headroom_bytes for p in probes if p.headroom_bytes]
        if headrooms:
            L.append("- For the same memory behaviour in normal generation, start ComfyUI with `--reserve-vram {:.0f}` "
                     "(GB).".format(max(headrooms) / est.GB + 0.5))
        if any(p["fits_memory"] and p["stream_bound"] for p in predictions):
            L.append("- Some sizes are slowed by weight transfers from RAM: faster RAM, or a smaller quant, helps.")
        offloaded = [p for p in predictions if p.get("offload") and not p.get("too_big") and p["confidence"] != "measured"]
        real_offload = [p for p in probes if p.status == "offloaded"]
        if offloaded:
            first = offloaded[0]
            if real_offload:
                basis = ("The offloading slowdown is calibrated on {} real offloaded probe(s) of this run (above): "
                         "sizes close to them are reliable, farther ones less.".format(len(real_offload)))
            else:
                basis = ("This part of the model is calibrated on one real case, not measured here, so treat these "
                         "times as an order of magnitude (set `allow_offload` to measure it).")
            L.append("- {} sizes need more than the ≈{} of VRAM your GPU has free (first: {}, ≈{} needed): the "
                     "weights that no longer fit next to the activations are offloaded to RAM, and the times shown "
                     "include a large slowdown (≈{} extra per step at {}). {} They are not run by the benchmark.".format(
                         len(offloaded), gb(guard.get("vram_capacity_bytes")), size_of(first),
                         gb(first["vram_need_bytes"]), _fmt_s(first["offload_step_s"]), size_of(first), basis))
        elif real_offload:
            L.append("- {} offloaded probe(s) ran above the memory guard (`measured, offloaded to RAM`): their weights "
                     "are streamed from system RAM, which is much slower.".format(len(real_offload)))
        too_big = [p for p in predictions if p.get("too_big")]
        if too_big:
            if real_offload:
                how = ("extrapolated from the {} offloaded probe(s) run near the limit. Close sizes are the most "
                       "reliable".format(len(real_offload)))
            else:
                how = ("an order of magnitude from the offloading model. Set `allow_offload` to calibrate it on 2 "
                       "probes near the limit")
            L.append("- From {} the benchmark stops on purpose (activations ≈{:.1f} GB, above the ≈{} safety ceiling) "
                     "so a probe cannot crash ComfyUI. The time, VRAM and RAM are still shown (`not run (safety)`): "
                     "{}. A real generation can go further by offloading.".format(
                         size_of(too_big[0]), too_big[0]["activation_gb"], gb(cost.activation_ceiling), how))
        if spilled:
            sizes_txt = ""
            if info.get("model_bytes") and info.get("vram_total"):
                sizes_txt = " ({:.1f} GB model, {:.0f} GB VRAM)".format(
                    info["model_bytes"] / est.GB, info["vram_total"] / est.GB)
            L.append("- Part of the GPU memory is kept in system RAM during the runs (`part in RAM` above)" + sizes_txt
                     + ". The amount is similar at every tested size: it comes from the model not fitting in VRAM, not "
                       "from the resolution. The measured times already include it.")
        ram_total = info.get("ram_total")
        if ram_total and info.get("model_bytes") and info["model_bytes"] > ram_total + (info.get("vram_total") or 0.0) * 0.8:
            L.append("- Model weights exceed RAM + VRAM: expect pagefile use and much slower runs.")
        if info.get("vendor") == "NVIDIA" and platform.system() == "Windows":
            L.append("- Windows + NVIDIA: if *CUDA - Sysmem Fallback Policy* is enabled, VRAM overflow spills silently to "
                     "shared memory (very slow) instead of failing. *Prefer No Sysmem Fallback* gives honest results.")

        # 6. Technical details, for bug reports
        L.append("")
        L.append("## Technical details (for bug reports)")
        L.append("")
        L.append("```text")
        L.append(hw.format_info(info))
        L.append("Target: {:.1f} s ({} frames @24 fps), aspect {:.2f}, {} steps, {} (sigmas {}), cfg {:g} ({:g} model evals/step)".format(
            duration, frames, aspect, steps, sampler_name, scheduler, cfg, cost.evals))
        L.append("Conditioning: {} text tokens, {} ref image(s){}, {} keyframe(s), {} ref video/audio rows".format(
            summary.text_len, len(summary.ref_images), " (scale with the canvas)" if summary.ref_images_follow_canvas else "",
            len(summary.keyframes), summary.ref_fixed_rows))
        L.append("Range tested: {:g} - {:g} MP | benchmark took {} | stop reason: {}".format(
            mp_range[0], mp_range[1], _fmt_s(bench_time), stop_reason or "n/a"))
        if guard["activation_budget_bytes"] is not None:
            L.append("Memory guard: no probe runs above a {:.1f} GB activation budget ({:g}% of {:.0f} GB VRAM minus "
                     "{:.1f} GB of weights kept resident, dynamic VRAM {})".format(
                         guard["activation_budget_bytes"] / est.GB, guard["max_vram_pct"],
                         guard["total_vram_bytes"] / est.GB, guard["resident_weights_bytes"] / est.GB,
                         "on" if guard["dynamic_vram"] else "off"))
            if guard.get("ram_reserve_bytes"):
                L.append("RAM guard: free system RAM is kept above {:.1f} GB (started at {} free); the next size is only "
                         "run if the last probe's RAM use still leaves that reserve.".format(
                             guard["ram_reserve_bytes"] / est.GB,
                             "n/a" if not guard.get("ram_available_start_bytes")
                             else "{:.1f} GB".format(guard["ram_available_start_bytes"] / est.GB)))
        L.append("")
        L.append("Full table:")
        L.append("  {:<6} {:<11} {:<8} {:<9} {:<7} {:<10} {:<10} {:<10} {:<9} {}".format(
            "MP", "size", "step", "total", "attn", "act. VRAM" if cost.memory_measured else "est. act.",
            "VRAM", "RAM", "conf.", "status"))
        for p in predictions:
            if p["ram_limited"]:
                status = "over RAM budget (not tested)"
            elif p.get("offload"):
                status = "offloads ≈{:.1f} GB to RAM, needs ≈{:.1f} GB VRAM (not tested)".format(
                    p["offload_bytes"] / est.GB, p["vram_need_bytes"] / est.GB)
            else:
                status = "ok" if p["fits_memory"] else "over VRAM budget (not tested)"
            if p["fits_memory"] and p["stream_bound"]:
                status += ", RAM-bandwidth bound"
            if not p["native"]:
                status += ", non-native"
            L.append("  {:<6.2f} {:<11} {:<8} {:<9} {:<7} {:<10} {:<10} {:<10} {:<9} {}".format(
                p["megapixels"], "{}x{}".format(p["width"], p["height"]), _fmt_s(p["step_s"]), _fmt_s(p["total_s"]),
                "{:.0f}%".format(100 * p["attention_share"]) if p["attention_share"] is not None else "n/a",
                "{:.1f} GB".format(p["activation_gb"]) if p["activation_gb"] else "n/a",
                mem_cell(p.get("vram_bytes"), p.get("vram_measured")), mem_cell(p.get("ram_bytes"), p.get("ram_measured")),
                p["confidence"], status))

        L.append("")
        L.append("Ladder:")
        for entry in ladder_log:
            L.append("  " + entry)
        L.append("Measurements:")
        for p in probes:
            peak = p.device_peak_bytes or p.peak_bytes
            if p.act_bytes is None:
                act = "activation n/a (no torch statistics)"
            else:
                theory = cost.theory_per_token * p.seq_len
                if theory:
                    used = "used" if p.act_bytes >= 0.25 * theory else "ignored, below 25% of theory"
                    act = "activation {:.1f} GB ({:.0f}% of theory, {})".format(
                        p.act_bytes / est.GB, 100 * p.act_bytes / theory, used)
                else:
                    act = "activation {:.1f} GB".format(p.act_bytes / est.GB)
            aimdo = "" if p.aimdo_bytes is None else " | aimdo pages {:.1f} GB".format(p.aimdo_bytes / est.GB)
            if p.headroom_bytes:
                aimdo += " | headroom asked {:.1f} GB, read back {}".format(
                    p.headroom_bytes / est.GB,
                    "n/a" if p.headroom_readback is None else "{:.1f} GB".format(p.headroom_readback / est.GB))
            dev_delta = "" if p.device_act_bytes is None else " | device delta in forward {:.1f} GB".format(
                p.device_act_bytes / est.GB)
            if p.ram_avail_min is None or p.ram_avail_start is None:
                ram = ""
            else:
                ram = " | free RAM {:.1f} GB (min {:.1f} GB)".format(p.ram_avail_start / est.GB, p.ram_avail_min / est.GB)
            if p.shared_spill_bytes is None:
                shared = ""
            else:
                shared = " | shared GPU memory +{:.2f} GB".format(p.shared_spill_bytes / est.GB)
            L.append("  [{}] {}x{} ({:.2f} MP, {} tokens): {} | first step {} | step {} | device VRAM peak {} | {}{}{}{}{}".format(
                p.kind, p.width, p.height, p.megapixels, p.seq_len,
                p.status + (" ({})".format(p.error) if p.error else ""), _fmt_s(p.first_step), _fmt_s(p.step_time),
                "n/a" if peak is None else "{:.1f} GB".format(peak / est.GB), act, aimdo, dev_delta, ram, shared))
        if attn_points:
            L.append("  attention kernel: {} lengths from {} to {} tokens ({})".format(
                len(attn_points), attn_points[0][0], attn_points[-1][0],
                ", ".join("{}k: {}".format(s // 1000, _fmt_s(t)) for s, t in attn_points[::2])))
        dec = "n/a" if not cost.decode_s_per_mpf else "{:.3f} s / MP-frame".format(cost.decode_s_per_mpf)
        L.append("Cost model per eval: {} s (alpha {}) | overhead {:.1f} s/run | first load {:.1f} s | VAE decode {}".format(
            repr(cost.compute_fit), "n/a" if cost.alpha is None else "{:.2f}".format(cost.alpha),
            cost.run_overhead, cost.first_load, dec))
        L.append("```")
        return "\n".join(L)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3HardwareInfo": MiniMaxH3HardwareInfo,
    "MiniMaxH3ResolutionBenchmark": MiniMaxH3ResolutionBenchmark,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3HardwareInfo": "MiniMax H3 Hardware Info",
    "MiniMaxH3ResolutionBenchmark": "MiniMax H3 Resolution Benchmark",
}
