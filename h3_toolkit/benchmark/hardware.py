import platform
import subprocess
import threading
import time

import torch

import comfy.model_management as mm

from .estimator import GB


def device():
    return mm.get_torch_device()


def _backend(dev):
    t = getattr(dev, "type", "cpu")
    if t == "cuda":
        return torch.cuda
    if t == "xpu" and hasattr(torch, "xpu"):
        return torch.xpu
    if t == "mps" and hasattr(torch, "mps"):
        return torch.mps
    return None


def synchronize(dev=None):
    backend = _backend(dev or device())
    if backend is not None:
        backend.synchronize()


def reset_peak(dev=None):
    dev = dev or device()
    backend = _backend(dev)
    if backend is not None and hasattr(backend, "reset_peak_memory_stats"):
        try:
            backend.reset_peak_memory_stats(dev)
        except Exception:
            pass


def peak_allocated(dev=None):
    """Peak bytes held by the torch allocator since the last reset."""
    dev = dev or device()
    backend = _backend(dev)
    try:
        if backend is torch.cuda or backend is getattr(torch, "xpu", None):
            return float(backend.max_memory_allocated(dev))
    except Exception:
        pass
    return None


def allocated_now(dev=None):
    """Bytes currently held by live torch tensors (None when the backend reports no statistics)."""
    dev = dev or device()
    backend = _backend(dev)
    try:
        if backend is torch.cuda or backend is getattr(torch, "xpu", None):
            return float(backend.memory_allocated(dev))
    except Exception:
        pass
    return None


def dynamic_vram_enabled():
    """True when ComfyUI runs with DynamicVRAM (comfy-aimdo): weights are paged, not statically placed."""
    try:
        import comfy.memory_management as cmm
        return bool(getattr(cmm, "aimdo_enabled", False))
    except Exception:
        return False


def aimdo_vram_bytes():
    """VRAM held by comfy-aimdo (paged weight pages), which torch's statistics do not count. None if unavailable."""
    try:
        import comfy_aimdo.control as ctl
        used = ctl.get_total_vram_usage()
        return float(used) if used else None
    except Exception:
        return None


def set_dynamic_headroom(value):
    """Ask comfy-aimdo to keep `value` bytes of VRAM free for torch allocations (what --reserve-vram does).

    Evicts weight pages at their next fault, not immediately. Returns the previous value to restore, or None
    when comfy-aimdo is not active.
    """
    try:
        import comfy_aimdo.control as ctl
        prev = int(ctl.get_simple_vram_headroom())
        ctl.set_simple_vram_headroom(int(value))
        return prev
    except Exception:
        return None


def get_dynamic_headroom():
    """Current comfy-aimdo VRAM headroom in bytes (read back after set_dynamic_headroom), None when not active."""
    try:
        import comfy_aimdo.control as ctl
        return float(ctl.get_simple_vram_headroom())
    except Exception:
        return None


def device_used(dev=None):
    """Bytes in use on the whole device, including allocations outside the torch caching allocator."""
    dev = dev or device()
    backend = _backend(dev)
    try:
        if backend is torch.cuda or (backend is getattr(torch, "xpu", None) and hasattr(backend, "mem_get_info")):
            free, total = backend.mem_get_info(dev)
            return float(total - free)
        if backend is getattr(torch, "mps", None):
            return float(torch.mps.driver_allocated_memory())
    except Exception:
        pass
    return None


def is_oom(exc):
    if mm.OOM_EXCEPTION is not Exception and isinstance(exc, mm.OOM_EXCEPTION):
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("out of memory", "outofmemory", "out_of_device_memory", "mps backend out of memory",
                                  "hip out of memory", "cudnn_status_alloc_failed", "cublas_status_alloc_failed"))


def measure_h2d_bandwidth(size_mb=512, repeats=4):
    """Host -> device copy bandwidth in bytes/s, from pinned memory (what ComfyUI weight streaming uses)."""
    dev = device()
    if _backend(dev) is None or dev.type == "mps":
        return None
    n = size_mb * 1024 * 1024
    host = dst = None
    try:
        try:
            host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        except Exception:
            host = torch.empty(n, dtype=torch.uint8)
        dst = torch.empty(n, dtype=torch.uint8, device=dev)
        dst.copy_(host, non_blocking=True)
        synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(repeats):
            dst.copy_(host, non_blocking=True)
        synchronize(dev)
        dt = time.perf_counter() - t0
        return n * repeats / dt if dt > 0 else None
    except Exception:
        return None
    finally:
        del host, dst
        mm.soft_empty_cache()


def _attention_backend():
    try:
        if mm.sage_attention_enabled():
            return "sage"
        if mm.flash_attention_enabled():
            return "flash-attn"
        if mm.xformers_enabled():
            return "xformers"
        if mm.pytorch_attention_enabled():
            return "pytorch sdpa"
    except Exception:
        pass
    return "split / sub-quadratic"


def _system_ram():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return float(vm.total), float(vm.available)
    except Exception:
        return None, None


def ram_available_bytes():
    """System RAM currently available (bytes), or None if it cannot be read."""
    return _system_ram()[1]


def wait_for_ram_settle(max_wait_s=45.0, tolerance_bytes=0.5 * GB, stable_needed=3):
    """Wait until free system RAM stops changing, e.g. while ComfyUI is still reading its models after startup.

    Returns (seconds_waited, settled). Settled is False when RAM kept moving until max_wait_s.
    """
    t0 = time.perf_counter()
    last = None
    stable = 0
    while True:
        now = ram_available_bytes()
        if now is None:
            return 0.0, True
        stable = stable + 1 if last is not None and abs(now - last) <= tolerance_bytes else 0
        last = now
        if stable >= stable_needed:
            return time.perf_counter() - t0, True
        if time.perf_counter() - t0 >= max_wait_s:
            return time.perf_counter() - t0, False
        time.sleep(1.0)


_SHARED_COUNTER = r"\GPU Adapter Memory(*)\Shared Usage"


def shared_gpu_bytes():
    """GPU memory held in system RAM, from the Windows counter 'GPU Adapter Memory / Shared Usage'.

    This is the memory Windows shows as 'Shared GPU memory' in Task Manager. Summed over all adapters.
    Returns None outside Windows or when the counter cannot be read. Costs about 2 s per call.
    """
    if platform.system() != "Windows":
        return None
    # invariant culture: a French Windows would print a decimal comma, which float() would not read
    command = ("(Get-Counter '" + _SHARED_COUNTER + "').CounterSamples | "
               "Measure-Object -Property CookedValue -Sum | ForEach-Object { "
               "$_.Sum.ToString([System.Globalization.CultureInfo]::InvariantCulture) }")
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True, text=True, timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        text = out.stdout.strip()
        return float(text) if out.returncode == 0 and text else None
    except Exception:
        return None


class SharedMemoryMonitor:
    """Tracks how much GPU memory spills into system RAM during one probe.

    The spill itself is done by the NVIDIA driver (CUDA sysmem fallback), so torch does not see it. The counter is
    sampled in a background thread, so the step timing of the probe is not affected by the sampling.
    """

    def __init__(self, interval_s=5.0):
        self.interval_s = interval_s
        self.base = None
        self.peak = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread = None

    def begin(self):
        """Read the baseline (before the probe starts) and start sampling in the background."""
        self.base = shared_gpu_bytes()
        if self.base is None:
            return self
        self.peak = self.base
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            value = shared_gpu_bytes()
            if value is None:
                continue
            self.samples += 1
            if self.peak is None or value > self.peak:
                self.peak = value

    def end(self):
        """Stop sampling and return the GPU memory that spilled into RAM during the probe, in bytes (None if unknown)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
        if self.base is None:
            return None
        last = shared_gpu_bytes()
        if last is not None and (self.peak is None or last > self.peak):
            self.peak = last
        if self.peak is None:
            return None
        return max(0.0, self.peak - self.base)


def _nvidia_driver():
    try:
        import pynvml
        pynvml.nvmlInit()
        v = pynvml.nvmlSystemGetDriverVersion()
        return v.decode() if isinstance(v, bytes) else v
    except Exception:
        return None


def _gpu_details(dev, info):
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(dev)
        hip = getattr(torch.version, "hip", None)
        info["vendor"] = "AMD" if hip else "NVIDIA"
        info["sm_count"] = p.multi_processor_count
        if hip:
            info["arch"] = getattr(p, "gcnArchName", None)
            info["runtime"] = "ROCm {}".format(hip)
            info["features"] = ["bf16"]
        else:
            cc = (p.major, p.minor)
            info["arch"] = "sm_{}{}".format(*cc)
            info["compute_capability"] = "{}.{}".format(*cc)
            info["runtime"] = "CUDA {}".format(torch.version.cuda)
            try:
                info["cudnn"] = torch.backends.cudnn.version()
            except Exception:
                pass
            info["driver"] = _nvidia_driver()
            feats = []
            if cc >= (8, 0):
                feats.append("bf16")
            if cc >= (8, 9):
                feats.append("fp8")
            if cc >= (10, 0):
                feats.append("nvfp4")
            info["features"] = feats
    elif dev.type == "xpu":
        info["vendor"] = "Intel"
        info["runtime"] = "XPU {}".format(getattr(torch.version, "xpu", "?"))
        info["features"] = ["bf16"]
    elif dev.type == "mps":
        info["vendor"] = "Apple"
        info["runtime"] = "MPS"
        info["features"] = ["bf16"] if hasattr(torch.backends.mps, "is_macos_or_newer") else []


def collect(model=None):
    dev = device()
    info = {
        "device": str(dev),
        "device_name": mm.get_torch_device_name(dev),
        "vendor": "CPU",
        "torch": torch.__version__,
        "attention": _attention_backend(),
        "dynamic_vram": dynamic_vram_enabled(),
        "vram_state": getattr(mm.vram_state, "name", str(mm.vram_state)),
        "cpu": platform.processor() or platform.machine(),
        "os": "{} {}".format(platform.system(), platform.release()),
    }
    try:
        _gpu_details(dev, info)
    except Exception:
        pass
    try:
        info["vram_total"] = float(mm.get_total_memory(dev))
        info["vram_free"] = float(mm.get_free_memory(dev))
    except Exception:
        info["vram_total"] = info["vram_free"] = None
    info["ram_total"], info["ram_free"] = _system_ram()
    if model is not None:
        for key, fn in (("model_bytes", lambda: float(model.model_size())),
                        ("model_dtype", lambda: str(model.model.get_dtype())),
                        ("model_loaded_bytes", lambda: float(model.loaded_size()))):
            try:
                info[key] = fn()
            except Exception:
                info[key] = None
    return info


def _gb(x):
    return "n/a" if x is None else "{:.1f} GB".format(x / GB)


def format_info(info):
    gpu = "GPU: {} [{}]".format(info["device_name"], info["device"])
    extras = [x for x in (info.get("arch"), info.get("compute_capability") and "CC " + info["compute_capability"],
                          info.get("sm_count") and "{} SM".format(info["sm_count"])) if x]
    if extras:
        gpu += " | " + ", ".join(extras)
    lines = [
        gpu,
        "VRAM total / free: {} / {}".format(_gb(info.get("vram_total")), _gb(info.get("vram_free"))),
        "System RAM total / available: {} / {}".format(_gb(info.get("ram_total")), _gb(info.get("ram_free"))),
        "PyTorch {}{}{}".format(info["torch"],
                                " | " + info["runtime"] if info.get("runtime") else "",
                                " | driver " + info["driver"] if info.get("driver") else ""),
        "Attention: {} | VRAM mode: {} | dynamic VRAM: {} | native formats: {}".format(
            info["attention"], info["vram_state"], "on" if info.get("dynamic_vram") else "off",
            ", ".join(info.get("features") or []) or "n/a"),
        "CPU: {} | {}".format(info["cpu"], info["os"]),
    ]
    if info.get("model_bytes"):
        lines.append("Model weights: {} ({})".format(_gb(info["model_bytes"]), info.get("model_dtype")))
    if info.get("h2d_bandwidth"):
        lines.append("RAM -> GPU bandwidth: {:.1f} GB/s".format(info["h2d_bandwidth"] / GB))
    return "\n".join(lines)
