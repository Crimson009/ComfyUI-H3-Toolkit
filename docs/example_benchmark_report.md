# H3 Resolution Benchmark: your result

- **Model:** `Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_int8_convrot.safetensors` (19.5 GB)
- **GPU:** cuda:0 NVIDIA GeForce RTX 5080 : cudaMallocAsync
- **VRAM:** 15.9 GB total, 14.5 GB free once the models are unloaded (before: 14.5 GB free)
- **RAM:** 63.9 GB total, 47.2 GB free at start
- **Video:** 15 s (362 frames at 24 fps), 8 steps
- **Test took:** 4 min

## Speed and memory by resolution for a 15 s video (8 steps)

`measured` = run on your GPU. `estimated` = predicted from the measured sizes (≈). `█` bars: sizes that fit in VRAM. `░` bars: predicted sizes that were not run (long bars are cut). Sizes that need more than your VRAM offload to RAM: the GPU is then full (`GB (full)`) and the time includes the offloading penalty.

| Resolution | MP | Time | Speed | VRAM | RAM | Status |
|---|---:|---:|---|---:|---:|---|
| 352x544 | 0.19 | 49 s | ██ | ≈5.3 GB | ≈19.6 GB | estimated |
| 416x608 | 0.25 | 66 s | ███ | ≈6.1 GB | ≈19.6 GB | estimated |
| 448x672 | 0.30 | 82 s | ████ | ≈6.7 GB | ≈19.6 GB | estimated |
| 480x736 | 0.35 | 2 min | █████ | ≈7.3 GB | ≈19.6 GB | estimated |
| 512x768 | 0.39 | 2 min | ██████ | ≈7.8 GB | ≈19.6 GB | estimated |
| 544x832 | 0.45 | 2 min | ███████ | ≈8.5 GB | ≈19.6 GB | estimated |
| 576x864 | 0.50 | 3 min | ████████ | ≈9.0 GB | ≈19.6 GB | estimated |
| 640x960 | 0.61 | 4 min | ████████████ | ≈10.5 GB | ≈19.6 GB | estimated |
| 672x1024 | 0.69 | 5 min | ██████████████ | ≈11.4 GB | ≈19.6 GB | estimated |
| 736x1088 | 0.80 | 6 min | ██████████████████ | 11.3 GB | 20.9 GB | measured, part in RAM |
| 768x1152 | 0.88 | 7 min | ██████████████████████ | 13.5 GB | 20.2 GB | measured, part in RAM |
| 832x1216 | 1.01 | 22 min | ████████████████████████████████████████ | 15.9 GB | 20.2 GB | measured, ≈0.8 GB offloaded to RAM |
| 832x1248 | 1.04 | 25 min | ████████████████████████████████████████ | 15.9 GB | 20.2 GB | measured, ≈1.1 GB offloaded to RAM |
| 864x1280 | 1.11 | ≈27 min | ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ | ≈15.9 GB (full) | ≈21.5 GB | not run (safety), ≈1.9 GB offloaded to RAM † |
| 896x1344 | 1.20 | ≈30 min | ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ | ≈15.9 GB (full) | ≈22.7 GB | not run (safety), ≈3.1 GB offloaded to RAM † |
| 960x1408 | 1.35 | ≈35 min | ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ | ≈15.9 GB (full) | ≈24.5 GB | not run (safety), ≈4.9 GB offloaded to RAM † |
| 992x1504 | 1.49 | ≈40 min | ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ | ≈15.9 GB (full) | ≈26.2 GB | not run (safety), ≈6.6 GB offloaded to RAM † |
| 1056x1568 | 1.66 | ≈47 min | ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ | ≈15.9 GB (full) | ≈28.2 GB | not run (safety), ≈8.6 GB offloaded to RAM † |
| 1088x1632 | 1.78 | ≈52 min | ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ | ≈15.9 GB (full) | ≈29.6 GB | not run (safety), ≈10.1 GB offloaded to RAM † |
| 1152x1728 | 1.99 | ≈1 h 01 | ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ | ≈15.9 GB (full) | ≈32.3 GB | not run (safety), ≈12.7 GB offloaded to RAM † |

- **VRAM**: highest GPU memory in use during the test. A high value at small sizes is normal: the GPU keeps as many weights as fit. `≈` (size not run): weights kept resident plus estimated activations (theory, conservative), never above your GPU's VRAM: `(full)` means the size needs more than the GPU has and the overflow goes to RAM.
- **RAM**: system RAM taken during the test, or `≈` a prediction for sizes not run (for an offloaded size, it includes the memory that no longer fits in VRAM).
- † above the H3 native size (≈1.03 MP): quality is not guaranteed.

## Why the test stopped

Memory limit reached on purpose: bigger sizes would use more VRAM than the safety budget (max_vram_pct). They were not run: their time is estimated, including the slowdown if they have to offload to RAM.

`allow_offload` was on: 2 single-step probe(s) were then run above that limit, spilling into system RAM, to measure the offloading slowdown.

## What to know

- Not counted in the times: text and reference encoding, loading models from disk.
- No VAE connected: video decoding time is not counted.
- `estimated` sizes were not run: raise `benchmark_max_duration` or narrow `min_mp` - `max_mp` to test them.
- The memory guard uses the theoretical estimate (conservative), not a measurement. It lowers the risk of an out-of-memory crash but cannot rule it out: lower `max_vram_pct` if you still run out of memory.
- For the same memory behaviour in normal generation, start ComfyUI with `--reserve-vram 12` (GB).
- 2 offloaded probe(s) ran above the memory guard (`measured, offloaded to RAM`): their weights are streamed from system RAM, which is much slower.
- From 864x1280 the benchmark stops on purpose (activations ≈13.7 GB, above the ≈13.0 GB safety ceiling) so a probe cannot crash ComfyUI. The time, VRAM and RAM are still shown (`not run (safety)`): extrapolated from the 2 offloaded probe(s) run near the limit. Close sizes are the most reliable. A real generation can go further by offloading.
- Part of the GPU memory is kept in system RAM during the runs (`part in RAM` above) (19.5 GB model, 16 GB VRAM). The amount is similar at every tested size: it comes from the model not fitting in VRAM, not from the resolution. The measured times already include it.
- Windows + NVIDIA: if *CUDA - Sysmem Fallback Policy* is enabled, VRAM overflow spills silently to shared memory (very slow) instead of failing. *Prefer No Sysmem Fallback* gives honest results.

## Technical details (for bug reports)

```text
GPU: cuda:0 NVIDIA GeForce RTX 5080 : cudaMallocAsync [cuda:0] | sm_120, CC 12.0, 84 SM
VRAM total / free: 15.9 GB / 14.5 GB
System RAM total / available: 63.9 GB / 47.2 GB
PyTorch 2.10.0+cu130 | CUDA 13.0
Attention: pytorch sdpa | VRAM mode: NORMAL_VRAM | dynamic VRAM: on | native formats: bf16, fp8, nvfp4
CPU: AMD64 Family 25 Model 33 Stepping 2, AuthenticAMD | Windows 11
Model weights: 19.5 GB (torch.bfloat16)
RAM -> GPU bandwidth: 13.1 GB/s
Target: 15.1 s (362 frames @24 fps), aspect 0.67, 8 steps, lcm (sigmas 1 -> 0), cfg 1 (1 model evals/step)
Conditioning: 1336 text tokens, 1 ref image(s), 0 keyframe(s), 0 ref video/audio rows
Range tested: 0.2 - 2 MP | benchmark took 4 min | stop reason: memory guard: 832x1216 is predicted to need 12.6 GB of activations, above the 12.4 GB safe budget (95% of 16 GB VRAM, 2.7 GB kept resident). Stopped before an out-of-memory crash.
Memory guard: no probe runs above a 12.4 GB activation budget (95% of 16 GB VRAM minus 2.7 GB of weights kept resident, dynamic VRAM on)
RAM guard: free system RAM is kept above 6.4 GB (started at 47.2 GB free); the next size is only run if the last probe's RAM use still leaves that reserve.

Full table:
  MP     size        step     total     attn    est. act.  VRAM       RAM        conf.     status
  0.19   352x544     6 s      49 s      n/a     2.6 GB     ≈5.3 GB    ≈19.6 GB   high      ok
  0.25   416x608     8 s      66 s      n/a     3.4 GB     ≈6.1 GB    ≈19.6 GB   high      ok
  0.30   448x672     10 s     82 s      n/a     4.0 GB     ≈6.7 GB    ≈19.6 GB   high      ok
  0.35   480x736     13 s     2 min     n/a     4.6 GB     ≈7.3 GB    ≈19.6 GB   high      ok
  0.39   512x768     15 s     2 min     n/a     5.1 GB     ≈7.8 GB    ≈19.6 GB   high      ok
  0.45   544x832     18 s     2 min     n/a     5.8 GB     ≈8.5 GB    ≈19.6 GB   high      ok
  0.50   576x864     21 s     3 min     n/a     6.3 GB     ≈9.0 GB    ≈19.6 GB   high      ok
  0.61   640x960     29 s     4 min     n/a     7.8 GB     ≈10.5 GB   ≈19.6 GB   high      ok
  0.69   672x1024    36 s     5 min     n/a     8.7 GB     ≈11.4 GB   ≈19.6 GB   high      ok
  0.80   736x1088    46 s     6 min     n/a     10.0 GB    11.3 GB    20.9 GB    measured  ok
  0.88   768x1152    55 s     7 min     n/a     11.1 GB    13.5 GB    20.2 GB    measured  ok
  1.01   832x1216    3 min    22 min    n/a     12.6 GB    15.9 GB    20.2 GB    measured  offloads ≈0.8 GB to RAM, needs ≈15.3 GB VRAM (not tested)
  1.04   832x1248    3 min    25 min    n/a     12.9 GB    15.9 GB    20.2 GB    measured  offloads ≈1.1 GB to RAM, needs ≈15.6 GB VRAM (not tested)
  1.11   864x1280    3 min    27 min    n/a     13.7 GB    ≈15.9 GB   ≈21.5 GB   high      offloads ≈1.9 GB to RAM, needs ≈16.4 GB VRAM (not tested), non-native
  1.20   896x1344    4 min    30 min    n/a     14.9 GB    ≈15.9 GB   ≈22.7 GB   medium    offloads ≈3.1 GB to RAM, needs ≈17.6 GB VRAM (not tested), non-native
  1.35   960x1408    4 min    35 min    n/a     16.7 GB    ≈15.9 GB   ≈24.5 GB   medium    offloads ≈4.9 GB to RAM, needs ≈19.4 GB VRAM (not tested), non-native
  1.49   992x1504    5 min    40 min    n/a     18.4 GB    ≈15.9 GB   ≈26.2 GB   medium    offloads ≈6.6 GB to RAM, needs ≈21.1 GB VRAM (not tested), non-native
  1.66   1056x1568   6 min    47 min    n/a     20.4 GB    ≈15.9 GB   ≈28.2 GB   medium    offloads ≈8.6 GB to RAM, needs ≈23.1 GB VRAM (not tested), non-native
  1.78   1088x1632   6 min    52 min    n/a     21.9 GB    ≈15.9 GB   ≈29.6 GB   medium    offloads ≈10.1 GB to RAM, needs ≈24.6 GB VRAM (not tested), non-native
  1.99   1152x1728   8 min    1 h 01    n/a     24.5 GB    ≈15.9 GB   ≈32.3 GB   medium    offloads ≈12.7 GB to RAM, needs ≈27.2 GB VRAM (not tested), non-native

Ladder:
  system RAM settle: waited 3 s
  warm-up 288x416: step 7 s
  scout 288x416: step 4 s
  736x1088: predicted step 50 s, measured 47 s
  768x1152: predicted step 57 s, measured 56 s
  allow_offload: probing above the memory guard (spills into system RAM)
  832x1216: offloaded probe, predicted step 3 min, measured 3 min (spill ≈0.8 GB)
  832x1248: offloaded probe, predicted step 3 min, measured 3 min (spill ≈1.1 GB)
Measurements:
  [scout] 288x416 (0.12 MP, 15178 tokens): ok | first step 5 s | step 4 s | device VRAM peak 13.5 GB | activation 0.1 GB (6% of theory, ignored, below 25% of theory) | aimdo pages 9.4 GB | headroom asked 11.5 GB, read back 11.5 GB | device delta in forward 5.4 GB | free RAM 47.2 GB (min 27.0 GB) | shared GPU memory +19.78 GB
  [ladder] 736x1088 (0.80 MP, 86998 tokens): ok | first step 48 s | step 47 s | device VRAM peak 11.3 GB | activation 0.1 GB (1% of theory, ignored, below 25% of theory) | aimdo pages 9.4 GB | headroom asked 11.5 GB, read back 11.5 GB | device delta in forward 5.4 GB | free RAM 47.2 GB (min 26.3 GB) | shared GPU memory +19.78 GB
  [ladder] 768x1152 (0.88 MP, 95854 tokens): ok | first step 57 s | step 56 s | device VRAM peak 13.5 GB | activation 0.1 GB (1% of theory, ignored, below 25% of theory) | aimdo pages 9.4 GB | headroom asked 11.5 GB, read back 11.5 GB | device delta in forward 5.4 GB | free RAM 47.2 GB (min 27.0 GB) | shared GPU memory +19.78 GB
  [offload] 832x1216 (1.01 MP, 108259 tokens): offloaded | first step 3 min | step 3 min | device VRAM peak 15.9 GB | activation 0.1 GB (1% of theory, ignored, below 25% of theory) | aimdo pages 9.4 GB | headroom asked 11.5 GB, read back 11.5 GB | device delta in forward 2.3 GB | free RAM 47.2 GB (min 27.0 GB) | shared GPU memory +19.81 GB
  [offload] 832x1248 (1.04 MP, 111041 tokens): offloaded | first step 3 min | step 3 min | device VRAM peak 15.9 GB | activation 0.1 GB (1% of theory, ignored, below 25% of theory) | aimdo pages 9.4 GB | headroom asked 11.5 GB, read back 11.5 GB | device delta in forward 2.3 GB | free RAM 47.2 GB (min 27.0 GB) | shared GPU memory +19.81 GB
  attention kernel: 5 lengths from 15178 to 212494 tokens (15k: 1 s, 86k: 35 s, 212k: 2 min)
Cost model per eval: 1.747*1 + 6.99e-05*S + 5.176e-09*S^2 s (alpha n/a) | overhead 1.0 s/run | first load 0.0 s | VAE decode n/a
```