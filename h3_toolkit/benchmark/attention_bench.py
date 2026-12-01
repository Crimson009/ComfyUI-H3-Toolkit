"""Times the exact attention call of the H3 DiT at arbitrary sequence lengths.

Dense attention is quadratic in the packed sequence length and dominates H3
at high resolutions, so it is measured at the target lengths instead of being
extrapolated from small sampling probes. Heads are independent, so a subset
of heads is timed and scaled, which keeps the memory footprint small.
"""

import logging
import time

import torch

import comfy.model_management as mm

from . import hardware as hw

log = logging.getLogger("H3Toolkit.benchmark")


def model_dims(model):
    """(num_layers, heads, head_dim, hidden, ffn, preferred_attention) of the H3 DiT, or None."""
    try:
        dm = model.model.diffusion_model
        blocks = dm.blocks
        attn = blocks[0].attn
        ffn = getattr(getattr(blocks[0], "mlp", None), "fc2", None)
        ffn = getattr(ffn, "in_features", None)
        return len(blocks), attn.heads, attn.head_dim, getattr(dm, "hidden_size", attn.heads * attn.head_dim), \
            ffn, getattr(attn, "comfy_attention", None)
    except Exception:
        return None


def activation_bytes_per_token(model, dims):
    """Theoretical peak activation bytes per packed token of one DiT block forward."""
    try:
        dtype_size = mm.dtype_size(model.model.get_dtype_inference())
    except Exception:
        dtype_size = 2
    if dims is None:
        return 3072 * 2 * 20
    _, heads, head_dim, hidden, ffn, _ = dims
    inner = heads * head_dim
    ffn = ffn or 4 * hidden
    attn_stage = 2 * hidden + 3 * inner + inner
    mlp_stage = 2 * hidden + 3 * ffn
    return int(max(attn_stage, mlp_stage) * dtype_size * 1.15)


def _attention_fn():
    try:
        import comfy.ldm.minimax.model as h3
        return h3.optimized_attention, h3.AttentionTensorContainer
    except Exception:
        from comfy.ldm.modules.attention import optimized_attention, AttentionTensorContainer
        return optimized_attention, AttentionTensorContainer


def bench(model, seq_lens, bench_heads=8, repeats=2, time_limit_s=120.0, memory_budget=None):
    """[(seq_len, seconds of attention for one full-model eval)], sorted by seq_len.

    memory_budget (bytes): a length is only timed if its q/k/v/output tensors (and the full score matrix
    for backends that materialise it) fit in the budget, so the benchmark never relies on catching an OOM.
    """
    dims = model_dims(model)
    if dims is None:
        return [], None
    layers, heads, head_dim, _, _, preferred = dims
    attn, Container = _attention_fn()
    dev = hw.device()
    try:
        dtype = model.model.get_dtype_inference()
    except Exception:
        dtype = torch.bfloat16
    if dtype not in (torch.float16, torch.bfloat16):
        dtype = torch.bfloat16 if mm.should_use_bf16(dev) else torch.float16
    topts = dict(model.model_options.get("transformer_options", {}))

    h = min(bench_heads, heads)
    points = []
    spent = 0.0
    dtype_size = mm.dtype_size(dtype)
    materialises_scores = hw._attention_backend() == "split / sub-quadratic"
    for s in sorted(set(int(x) for x in seq_lens)):
        if spent > time_limit_s:
            break
        if memory_budget:
            def need(heads_):
                # q, k, v and the output, with a 1.5x allowance for kernel workspaces
                n = 4 * heads_ * s * head_dim * dtype_size * 1.5
                return n + (heads_ * s * s * dtype_size if materialises_scores else 0)
            while h >= 1 and need(h) > memory_budget:
                h //= 2
            if h < 1:
                log.info("H3 attention micro-benchmark stopped at %d tokens: would exceed the memory budget", s)
                break
        while h >= 1:
            q = k = v = out = None
            try:
                q = torch.randn(1, h, s, head_dim, device=dev, dtype=dtype)
                k = torch.randn_like(q)
                v = torch.randn_like(q)

                def call():
                    return attn(Container(q), Container(k), Container(v), h, preferred_attention=preferred,
                                mask=None, skip_reshape=True, transformer_options=topts)

                if not points:
                    out = call()
                    hw.synchronize(dev)
                    out = None
                best = None
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    out = call()
                    hw.synchronize(dev)
                    dt = time.perf_counter() - t0
                    out = None
                    best = dt if best is None else min(best, dt)
                    spent += dt
                points.append((s, best * layers * heads / h))
                break
            except mm.InterruptProcessingException:
                raise
            except Exception as e:
                if not hw.is_oom(e):
                    log.warning("H3 attention micro-benchmark failed at %d tokens: %s", s, e)
                    return points, dims
                h //= 2
            finally:
                del q, k, v, out
                mm.soft_empty_cache()
        if h < 1:
            break
    return points, dims
