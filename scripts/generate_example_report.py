"""Generate an example benchmark report (no ComfyUI / torch needed)."""
import importlib.util
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _stub_comfy():
    torch = types.ModuleType("torch")
    torch.float32 = object()
    torch.is_tensor = lambda x: False
    torch.as_tensor = lambda *a, **k: None
    torch.nn = types.ModuleType("torch.nn")
    torch.nn.functional = types.ModuleType("F")
    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = torch.nn
    sys.modules["torch.nn.functional"] = torch.nn.functional
    comfy = types.ModuleType("comfy")
    mm = types.ModuleType("comfy.model_management")
    mm.InterruptProcessingException = Exception
    mm.unload_all_models = lambda: None
    mm.unload_model_and_clones = lambda *a, **k: None
    mm.soft_empty_cache = lambda *a, **k: None
    sys.modules["comfy"] = comfy
    sys.modules["comfy.model_management"] = mm
    for name in ("nested_tensor", "sample", "samplers", "utils"):
        sys.modules["comfy." + name] = types.ModuleType(name)


def main():
    _stub_comfy()
    sys.path.insert(0, ROOT)
    from h3_toolkit.benchmark import estimator as est
    from h3_toolkit.benchmark import nodes as nd

    GB = est.GB
    frames = 362
    aspect = 768 / 1152
    canvases = est.candidate_canvases(aspect, 2.0, min_mp=0.2)
    # the second offload probe is a 4% step, between two grid points
    if (832, 1248) not in canvases:
        canvases.append((832, 1248))
        canvases.sort(key=lambda wh: wh[0] * wh[1])

    def probe(w, h, seq, step, kind="ladder", status="ok"):
        p = est.Probe(w, h, frames, seq, kind=kind)
        p.status = status
        p.step_times = [step, step]
        p.first_step = step + 1
        p.single_step = step if status == "offloaded" else None
        p.evals = 1
        p.device_peak_bytes = {736: 11.3, 768: 13.5}.get(w, 15.9 if status == "offloaded" else 13.5) * GB
        p.act_bytes = 0.1 * GB
        p.aimdo_bytes = 9.4 * GB
        p.headroom_bytes = 11.5 * GB
        p.headroom_readback = 11.5 * GB
        p.device_act_bytes = (5.4 if w < 800 else 2.3) * GB
        p.ram_avail_start = 47.2 * GB
        p.ram_avail_min = {736: 26.3, 768: 27.0}.get(w, 27.0) * GB
        p.shared_spill_bytes = (19.78 if w < 800 else 19.81) * GB
        return p

    summary = est.ConditionSummary(1336, ref_images=[(1, 1)])
    probes = [
        probe(288, 416, 15178, 4, "scout"),
        probe(736, 1088, 86998, 47),
        probe(768, 1152, 95854, 56),
        # allow_offload: the two sizes still under the safety ceiling. 832x1216 is the real 22 min run;
        # 832x1248 is the next small step (about 4% more), a bit slower.
        probe(832, 1216, summary.seq_len(832, 1216, frames), 165, "offload", "offloaded"),
        probe(832, 1248, summary.seq_len(832, 1248, frames), 185, "offload", "offloaded"),
    ]
    # activation theory matched to the user's stop at 832x1216 (12.6 GB activations vs 12.4 GB budget at 95%)
    s832 = summary.seq_len(832, 1216, frames)
    cm = est.CostModel(
        probes, 8, 1, 15.9 * GB, 19.5 * GB, None, 13.1 * GB, None, (12.6 * GB) / s832,
        vram_capacity=14.5 * GB, resident_weights=2.7 * GB, layers=50, activation_budget=12.4 * GB,
    )
    attn = [(15178, 1), (30000, 6), (86998, 35), (119000, 65), (212494, 120)]
    dims = (50, 24, 128, 2048, 8192)
    total_vram = 15.9 * GB
    measured = [p for p in probes if p.kind != "scout"]
    predictions = []
    for wh in canvases:
        s = summary.seq_len(wh[0], wh[1], frames)
        near = next((pr for pr in measured if pr.width == wh[0] and pr.height == wh[1]), None)
        is_measured = near is not None
        p = cm.predict(wh[0], wh[1], frames, s, offload=not is_measured or near.status == "offloaded")
        if is_measured:
            p["too_big"] = False
        p["fits_memory"] = cm.fits_memory(s)
        p["vram_measured"] = p["ram_measured"] = False
        p["ram_limited"] = False
        if is_measured:
            p.update(
                vram_bytes=near.device_peak_bytes,
                vram_measured=True,
                ram_bytes=max(0.0, near.ram_avail_start - near.ram_avail_min),
                ram_measured=True,
                confidence="measured",
                offload=near.status == "offloaded",
            )
        else:
            vram = total_vram if p["offload"] else min(p["vram_need_bytes"], total_vram)
            p.update(
                vram_bytes=vram,
                ram_bytes=21e9 + p["offload_bytes"],
                confidence="high" if s < 120000 else "medium",
            )
        predictions.append(p)

    stop = (
        "memory guard: 832x1216 is predicted to need 12.6 GB of activations, above the 12.4 GB "
        "safe budget (95% of 16 GB VRAM, 2.7 GB kept resident). Stopped before an out-of-memory crash."
    )
    ladder = [
        "system RAM settle: waited 3 s",
        "warm-up 288x416: step 7 s",
        "scout 288x416: step 4 s",
        "736x1088: predicted step 50 s, measured 47 s",
        "768x1152: predicted step 57 s, measured 56 s",
        "allow_offload: probing above the memory guard (spills into system RAM)",
        "832x1216: offloaded probe, predicted step 3 min, measured 3 min (spill ≈0.8 GB)",
        "832x1248: offloaded probe, predicted step 3 min, measured 3 min (spill ≈1.1 GB)",
    ]
    info = {
        "model_name": "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_int8_convrot.safetensors",
        "model_bytes": 19.5 * GB,
        "model_dtype": "torch.bfloat16",
        "device": "cuda:0",
        "device_name": "cuda:0 NVIDIA GeForce RTX 5080 : cudaMallocAsync",
        "arch": "sm_120",
        "compute_capability": "12.0",
        "sm_count": 84,
        "vram_total": 15.9 * GB,
        "vram_free": 14.5 * GB,
        "vram_free_before": 14.5 * GB,
        "aimdo_before": 0.0,
        "ram_total": 63.9 * GB,
        "ram_free": 47.2 * GB,
        "vendor": "NVIDIA",
        "h2d_bandwidth": 13.1 * GB,
        "dynamic_vram": True,
        "torch": "2.10.0+cu130",
        "runtime": "CUDA 13.0",
        "attention": "pytorch sdpa",
        "vram_state": "NORMAL_VRAM",
        "features": ["bf16", "fp8", "nvfp4"],
        "cpu": "AMD64 Family 25 Model 33 Stepping 2, AuthenticAMD",
        "os": "Windows 11",
    }
    guard = {
        "activation_budget_bytes": 12.4 * GB,
        "resident_weights_bytes": 2.7 * GB,
        "max_vram_pct": 95,
        "total_vram_bytes": 15.9 * GB,
        "dynamic_vram": True,
        "ram_reserve_bytes": 6.4 * GB,
        "ram_available_start_bytes": 47.2 * GB,
        "ram_limit_tokens": None,
        "vram_capacity_bytes": 14.5 * GB,
    }
    report = nd.MiniMaxH3ResolutionBenchmark._report(
        info, summary, cm, probes, predictions, frames, 15.1, aspect, 8, "lcm", "1 -> 0", 1.0, False,
        attn, dims, ladder, stop, 240, (0.2, 2.0), guard,
    )
    out = os.path.join(ROOT, "docs", "example_benchmark_report.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()