# ComfyUI MiniMax H3 Toolkit

A suite of ComfyUI nodes for MiniMax H3 workflows. New categories can be added over time (see
[Adding nodes](#adding-nodes)).

| Category | Node | What it does |
|---|---|---|
| `H3 Toolkit/audio` | **MiniMax H3 Audio Enhance (Light)** | Cleans a generated soundtrack without any model: high-pass, spectral denoise, loudness (LUFS), peak limiter. |
| `H3 Toolkit/audio` | **MiniMax H3 Audio Enhance (AI)** | Neural denoising (RNNoise or DeepFilterNet), then loudness and limiter. |
| `H3 Toolkit/benchmark` | **MiniMax H3 Hardware Info** | Summary of your GPU, VRAM, RAM, PyTorch and attention backend. |
| `H3 Toolkit/benchmark` | **MiniMax H3 Resolution Benchmark** | Real sampling probes with your own model, then the largest resolution your GPU can generate. |

---

## Installation

1. Copy (or `git clone`) this folder into your ComfyUI `custom_nodes` directory, for example:

   ```
   ComfyUI/custom_nodes/ComfyUI-H3-Toolkit/
   ```

   The folder must contain `__init__.py`, `h3_toolkit/` and `js/` at its root.

   > **Upgrading from `ComfyUI-H3-HardwareBench`:** this toolkit replaces it and registers the same benchmark nodes.
   > Delete the old folder, otherwise ComfyUI loads both.

2. Restart ComfyUI.

3. The nodes appear under **H3 Toolkit/audio** and **H3 Toolkit/benchmark**.

Nothing else is required: the benchmark relies on ComfyUI's own model management (NVIDIA CUDA, AMD ROCm, Intel XPU,
Apple MPS) and the audio nodes only need `numpy` and `scipy`, which ComfyUI already installs.
A category that fails to load (for example a missing dependency) is logged and skipped; the others still load.

Optional Python packages:

| Package | Used by | Install (in ComfyUI's Python) |
|---|---|---|
| `psutil` | benchmark: system RAM figures (usually already installed with ComfyUI) | `python -m pip install psutil` |
| `pynvml` | benchmark: NVIDIA driver version in the report | `python -m pip install pynvml` |
| `pyrnnoise` | Audio Enhance (AI), backend `rnnoise` | `python -m pip install pyrnnoise --no-deps` |
| `deepfilternet` | Audio Enhance (AI), backend `deepfilternet` | `python -m pip install deepfilternet` |

With the Windows portable build, run pip as `python_embeded\python.exe -m pip install ...`.

---

## Audio enhancement

Two nodes that take the decoded soundtrack of a generated video (`AUDIO`) and give it back improved (`AUDIO`, plus a
`report` text). **The duration is never changed**, so the sound stays in sync with the video. Only the sample rate can
change, and only if you ask for it.

| | Light | AI |
|---|---|---|
| Model | none | RNNoise (tiny recurrent net) or DeepFilterNet |
| VRAM | none | none, runs on the CPU |
| Denoise | spectral gating, learns the noise from the quiet moments of the clip | neural, trained on speech |
| Best for | steady hiss / hum, any content | dialogue |
| Extra packages | none | `pyrnnoise` or `deepfilternet` |

Both finish with the same stages: loudness normalisation (ITU-R BS.1770 LUFS), look-ahead peak limiter, and an
optional resample.

### Where to plug them

In a 2-pass workflow like `Easy_MMH3_2pass_chunked_RIFE_upscale_V6`, the audio is decoded **once**, from the 1st pass
sampler output by `VAEDecodeAudio`, and goes to both `Save Video` nodes. The 2nd pass (Ultimate Latent Upscaler, with
spatial and temporal chunking, then `VAEDecodeTiled`) only produces images, and RIFE only changes the frame rate. The
audio is never touched by the upscale, so it is enhanced once, as one piece (no seams between chunks):

```
SamplerCustomAdvanced (1st pass)
        │ LATENT
   VAEDecodeAudio ──AUDIO──> [ MiniMax H3 Audio Enhance ] ──AUDIO──┬──> Save Video 1st pass  (audio)
                                                                   └──> Save Video 2nd pass  (audio)
```

Insert one enhance node and rewire both `audio` inputs to its output. Any node that takes an `AUDIO` input works the
same way.

### Audio Enhance (Light)

| Input | Default | Description |
|---|---|---|
| `audio` | - | Decoded audio. |
| `highpass_hz` | `70` | Zero-phase high-pass (no phase shift, no delay) that removes rumble and DC. `0` = off. |
| `denoise` | `0.3` | Strength of the spectral-gating denoiser (`0` = off, up to 24 dB of attenuation). Start low: too high sounds watery. |
| `noise_percentile` (optional) | `10` | Share of the quietest frames used to learn the noise profile. Lower if the clip has silences, higher if it never gets quiet. |
| *finishing inputs* | | See below. `output_sample_rate` defaults to `keep`. |

How the denoiser works: it learns the noise spectrum from the quietest frames of the clip itself, then applies a smoothed
spectral gain, identical on all channels (the stereo image is preserved). It assumes **stationary** noise. It checks that
the quiet frames are really quieter than the rest of the clip (the *confidence* in the report): a steady tone or a clip
without any pause is left alone rather than mistaken for noise, and the strength is scaled down when the contrast is low.

### Audio Enhance (AI)

| Input | Default | Description |
|---|---|---|
| `audio` | - | Decoded audio. |
| `backend` | `rnnoise` | `rnnoise` or `deepfilternet` (see below). |
| `strength` | `1.0` | Wet / dry mix of the neural denoiser. These models are trained on speech and remove anything that is not speech: lower it to keep some ambience. |
| `highpass_hz` | `60` | Zero-phase high-pass applied before the denoiser. `0` = off. |
| *finishing inputs* | | See below. `output_sample_rate` defaults to `48000`. |

The clip is resampled to 48 kHz, denoised, mixed with the dry signal, and the model latency is compensated so the
result stays aligned with the video.

- **`rnnoise`**: RNNoise through the `pyrnnoise` package. Small, CPU only, no model download. Install with
  `python -m pip install pyrnnoise --no-deps` (`--no-deps` avoids pulling `audiolab` and `matplotlib`, which are not used).
  Tested on real speech: the result is aligned to within a couple of samples and noise-only passages drop by more than 15 dB.
- **`deepfilternet`**: higher quality, `python -m pip install deepfilternet`. When this was written it had no prebuilt wheel for
  Python 3.13 (it needs Python 3.12 or older). **Not tested with the real package**: only the glue code is tested, against a
  stand-in with the same API. If the package is missing, the node stops with an error that says how to install it.

### Finishing inputs (both nodes)

| Input | Default | Description |
|---|---|---|
| `normalize_loudness` | `True` | Bring the integrated loudness to `target_lufs`. Skipped if the clip is too quiet (below -55 LUFS), so silence is never boosted into hiss. |
| `target_lufs` | `-16` | Online video: -14 to -16. Broadcast: -23. |
| `max_gain_db` | `18` | Largest gain, up or down, that the loudness stage may apply. |
| `limiter` | `True` | Look-ahead peak limiter after the gain stage, so boosting cannot clip. |
| `ceiling_db` | `-1` | Maximum sample peak after limiting. Keep about -1 dBFS for lossy encoding (AAC). |
| `output_sample_rate` | `keep` (Light) / `48000` (AI) | `keep`, `44100` or `48000`. Resampling keeps the duration. |

Outputs: `audio`, and `report` (loudness and peak before and after, gain applied, limiter reduction, exact duration check).
The report is also displayed on the node.

### Notes and limits

- **Enhance the whole soundtrack, not chunk by chunk**: the loudness and the denoiser are measured over the clip, and
  separate chunks would get different levels and textures.
- Loudness is measured per ITU-R BS.1770-4 with every channel at weight 1 (right for mono and stereo). A mono clip reads
  3 dB lower than the same signal played on two channels.
- The limiter works on sample peaks, not inter-sample true peaks: keep a margin (`ceiling_db` -1).
- `Save Video Pixaroma` writes the audio as 16-bit PCM and clips at 0 dBFS before encoding to AAC, so a limiter before it
  is useful. Its own `audio_fade_ms` option is the right tool for a click at the very start of the clip.
- A light denoise (`0.2`-`0.4`) is usually enough. For speech with background music, prefer a low `strength`.
- Upscaling the sample rate does not add information: `output_sample_rate` is only about compatibility.

---

## Hardware benchmark

Two nodes that tell you **which resolution your GPU can actually generate** with a MiniMax H3 video model, for a given
video duration, number of steps and time budget.

- **MiniMax H3 Hardware Info**: summary of your GPU, VRAM, RAM, PyTorch and attention backend.
- **MiniMax H3 Resolution Benchmark**: runs short real sampling probes with your own model, prompt and
  references, then predicts the largest resolution reachable in your time budget.

The benchmark is meant to be run *before* a real generation, so you know what to aim for.

---

### Where to plug the benchmark

The benchmark must receive **the same objects as your real generation**:

```
Load Diffusion Model (H3 int8 / bf16)
  -> [LoRA loaders, e.g. turbo LoRA]
  -> ModelSamplingMiniMaxH3
  -> MODEL ───────────────────────────────┐
                                           │
Load CLIP (qwen3vl) ─┐                     │
Load VAE ────────────┼─> MiniMax H3 Reference to Video (or Image to Video)
Prompt / refs ───────┘        │ positive, latent
                              │
                              ├──> MiniMax H3 Resolution Benchmark
                              │        (model, positive, latent, sampler, sigmas, vae, negative)
                              │        outputs: report, benchmark_json
                              v
                        your real sampler / generation
```

- `model`: the model **after** LoRAs and `ModelSamplingMiniMaxH3`. LoRA weights and sigma shift change the timings.
- `positive` / `latent`: outputs of the same H3 conditioning node you use for generation (the `latent` is that
  node's `LATENT` output). Take `positive` **after the last guide / reference node** (e.g. after every
  Add Guide), so that all reference images, videos and keyframes are part of the conditioning being measured.
- `sampler` / `sigmas`: the `SAMPLER` (e.g. KSamplerSelect) and `SIGMAS` (e.g. BasicScheduler) outputs that feed your
  real SamplerCustomAdvanced. They define the sampler and the number of steps.
- `negative` (optional): only used when `cfg != 1`. Same cost as positive.
- `vae` (optional): connect it to include VAE decoding time in the estimates.

---

### MiniMax H3 Hardware Info

Summary of the machine, for bug reports and for a first look at your setup.

| Input | Default | Description |
|---|---|---|
| `measure_bandwidth` | `True` | Measures RAM -> GPU copy speed (what weight offloading depends on). |
| `model` (optional) | - | If connected, adds model weight size and dtype. |

Output: `hardware_info` (text).

---

### MiniMax H3 Resolution Benchmark

#### How it works

1. **Scout probe.** A small real sampling run (around 0.12 MP) gauges how fast the GPU is. Its size is halved
   (down to 0.03 MP) before running if it is predicted not to fit the memory budget (see below).
2. **Attention timing.** The exact attention kernel of the H3 DiT (sage, flash, SDPA or xformers, whatever
   ComfyUI selected) is timed at every sequence length in your range. Attention grows quadratically with the
   resolution, so this is what makes high-resolution predictions reliable.
3. **Ladder.** Real probes climb from `min_mp` towards `max_mp`. Each size is chosen from the measurements so far.
   Only the first two probes run several steps; later ones run a single step.
4. **Stop at the first limit:**
   - `max_mp` reached;
   - **memory guard**: the next size is predicted to need more activation memory than the safe budget (see
     "Memory safety" below). The benchmark stops *before* running it;
   - performance cliff (a step more than 1.75x slower than predicted, typical of VRAM spilling into shared
     memory on Windows/NVIDIA): the ladder searches between the last size that worked and the slow one;
   - out of memory: only a last resort if the prediction was wrong. The ladder then searches below the size
     that failed. On some setups an out-of-memory error cannot be recovered from and ComfyUI may crash, which is
     why the guard exists;
   - a single step would exceed `step_max_duration`;
   - the total `benchmark_max_duration` would be exceeded.
5. **Predictions.** Every candidate size (multiples of 32, same aspect ratio as your latent) gets a predicted
   time, VRAM and RAM use. They are all listed in the report table.

#### Memory safety

Running out of memory can crash ComfyUI instead of raising a clean error, so the benchmark never relies on
catching it:

- Before each probe it predicts the activation memory of the next size. The first predictions come from the model
  architecture; after that, the real activation memory of every forward pass is measured and extrapolated, with a
  safety margin on anything beyond the largest measured size.
- The budget is `max_vram_pct` of your VRAM minus the weights that have to stay resident on the GPU (a few
  blocks with dynamic VRAM, a larger share without it).
- A size above the budget is never run. Close to the budget the ladder climbs in smaller steps, so each
  prediction is a short extrapolation.
- The attention timing test also sizes its tensors to stay inside the budget.
- The benchmark first unloads every model ComfyUI holds and empties the caches, so each run starts from the same VRAM
  state (a previous generation, a text encoder or a VAE left in VRAM would otherwise change the memory the probes
  really have). The VRAM state before that is shown in the report. Your next generation simply reloads what it needs.
- Each probe then unloads this model again (only this model and its clones), so every size starts from the same
  VRAM state. Otherwise the weights left resident by the previous probe change the result from one run to the next.
- During a probe the benchmark asks ComfyUI's dynamic VRAM to keep the predicted activation memory free. The request
  is read back and shown per probe. Dynamic VRAM applies it when weights are paged in, so it is a request, not a
  guarantee.
- Sizes above the guard are listed as `not run` in the report. Their time and memory are
  predictions, not measurements.

#### Offloading to RAM (sizes that need more than your VRAM)

A real generation can never use more VRAM than the GPU has. When weights + activations need more than the VRAM that is
free once the models are unloaded, the overflow is pushed into system RAM and the generation gets much slower (a cliff,
not a smooth slowdown). For sizes that were not run, the report therefore:

- **caps the VRAM** at your GPU's VRAM (shown as `≈15.9 GB (full)`), instead of the theoretical need;
- **adds the overflow to the RAM estimate** (and marks the size `not run (RAM)` if it would leave less than the RAM
  reserve);
- **adds an offloading time penalty**: per model evaluation, `blocks x activation memory x 2 passes / host -> GPU
  bandwidth`. The constant (`OFFLOAD_PASSES` in `estimator.py`) is calibrated on one real case (RTX 5080 16 GB, 19.5 GB
  model, 15 s video: 0.88 MP in 8 min, 1.0 MP in 22-24 min instead of 10 min). Treat these times as an order of
  magnitude, and please report real timings of offloaded sizes.

**Measuring it: `allow_offload`.** When the memory guard stops the ladder, this option runs up to **2 single-step
probes** above it, only on sizes predicted to spill into RAM (never a size that would exceed RAM + VRAM):

- The first probe is the smallest size above the limit (smallest spill, shortest step). The second has at least 25% more
  tokens, so the growth of the penalty can be seen.
- A probe is skipped if its predicted step exceeds `step_max_duration`, does not fit the remaining `benchmark_max_duration`, or
  if the spill would take free RAM below the reserve.
- Their status is `offloaded`: they never enter the compute fit (their time includes the spill). The extra time per
  evaluation (measured minus what compute alone predicts) replaces the calibrated constant: one probe scales it with the
  activation memory, two probes give the growth between them (never below linear). Probed sizes show
  `measured, offloaded to RAM`.
- If a probe runs out of memory, the report says offloading is not available on this system (Sysmem Fallback disabled)
  and the sizes above stay `not run`. Without the fallback the out-of-memory error can crash ComfyUI: leave the option off
  unless you know the fallback is enabled.

Offloaded sizes appear in the table with their (long) predicted time and `(full)` VRAM. Offloading relies on the NVIDIA
*Sysmem Fallback Policy*; with *Prefer No Sysmem Fallback* these sizes run out of memory instead.

#### System RAM

VRAM is not the only memory a generation uses. When weights or buffers do not fit in VRAM, the system RAM takes
over, and on Windows an overflow can spill into RAM without an error. So the benchmark also watches free system RAM:

- Free RAM is sampled at the start of each probe and during its steps. The lowest value is reported per probe, with
  the drop the probe caused.
- It must stay above a reserve of `max(4 GB, 10% of total RAM)` (about 6.4 GB on a 64 GB machine). Each probe starts
  from the same free RAM, because the model is unloaded first. The RAM drop of a probe is predicted from the probes
  already run: the largest drop seen is a floor (the weight reload), and the growth with tokens is the slope between
  the smallest and the largest probe. The next size is only run if the predicted drop still leaves the reserve.
  Otherwise the ladder stops with a `RAM guard` reason, and sizes that would break the reserve are listed as
  `not run (RAM)`.
- The reserve is a fixed value in the code (`RAM_RESERVE_GB`). The Measurements lines show how much RAM each probe used,
  so you can check whether the reserve is too strict or too loose on your machine.
- Right after ComfyUI starts, RAM keeps dropping while models are still being read. So the benchmark first waits for
  free RAM to settle (up to 45 s) and runs one untimed warm-up step before the scout. Without this, the one-time drop
  was read as per-token growth and the guard stopped at once. Start a benchmark once ComfyUI is idle; the Ladder lines
  say how long it waited.

Each line of **Measurements** also shows the activation memory read from PyTorch for that probe (and whether it was
used or ignored), and the VRAM held by comfy-aimdo's paged weights. Include these lines when you report a memory
problem: they show whether the guard is working from real readings or from the theoretical estimate.

**Shared GPU memory (Windows only).** When the NVIDIA driver moves part of the GPU memory into system RAM, no
out-of-memory error happens: the run just gets slower. PyTorch cannot see this, so the benchmark reads Windows' own
counter (*GPU Adapter Memory / Shared Usage*, the same value as *Shared GPU memory* in Task Manager) every few seconds
during each probe. The Measurements lines show `shared GPU memory +X GB` (the increase during the probe). A probe that
spilled at least 0.5 GB is marked `part in RAM` in SPEED BY RESOLUTION. For a model larger than the VRAM, this amount
is similar at every size: it is the model not fitting, not the resolution. The measured time already includes it. Sizes that were not run are predicted without this spill, so their time can be optimistic
if they would spill. Each reading takes about 2 s in the background; the step timing is not affected.

If the benchmark stops early and you know your GPU can go higher, raise `max_vram_pct`. If ComfyUI still runs out
of memory, lower it and close other GPU applications (browsers, games, other ComfyUI instances).

#### Inputs

**Required**

| Input | Default | Description |
|---|---|---|
| `model` | - | Model used for generation (after LoRAs and patches). |
| `positive` | - | Positive conditioning of the H3 conditioning node. |
| `latent` | - | Latent output of the same node (gives aspect ratio and default duration). |
| `target_duration_s` | `0` | Video duration to plan for. `0` = duration of the latent. |
| `sampler` | - | `SAMPLER` of your real generation (e.g. KSamplerSelect). Connection only, no value shown. |
| `sigmas` | - | `SIGMAS` of your real generation (e.g. BasicScheduler). The number of steps is the number of sigmas - 1, so a turbo LoRA's 6 or 8 steps are picked up automatically. Connection only. |
| `cfg` | `1.0` | CFG of your real generation. Anything other than 1.0 roughly doubles the cost per step. |
| `min_mp` | `0.2` | Smallest resolution worth considering (megapixels). |
| `max_mp` | `2.0` | Largest resolution considered. The H3 native canvas is about 1.03 MP. |
| `precision` | `standard` | Ladder granularity: `quick` (x2 per probe), `standard` (x1.6), `thorough` (x1.35, more timed steps). |
| `step_max_duration` | `300` | Longest single sampling step a probe may run, in seconds. |
| `benchmark_max_duration` | `900` | Total time the benchmark may spend probing, in seconds (900 = 15 min). |
| `ref_image_scaling` | `auto` | How reference images scale with the canvas: `match`, `fixed` or auto-detect. |
| `max_vram_pct` | `95` | Memory safety limit (50-95). A size predicted to push VRAM use above this share is never probed. The default is 95: on an RTX 5080, 5 or 6 benchmarks at 95 ran without a single out-of-memory error. It is a theoretical limit, not a guarantee, and it depends on what else is in VRAM: if ComfyUI runs out of memory, lower it (for example to 82). |
| `allow_offload` | `False` | When the memory limit is reached, run up to 2 single-step probes above it if they would only spill into system RAM (enough free RAM, time left in the budget). Gives **real offloading timings** instead of an estimate. **Risk:** it only works with the NVIDIA *Sysmem Fallback Policy* enabled; otherwise the probe runs out of memory and may crash ComfyUI. |

**Optional**

| Input | Description |
|---|---|
| `negative` | Negative conditioning (only used when `cfg != 1`). |
| `vae` | Video VAE, to include decoding time. |
`sampler` and `sigmas` are required: connect them to the same nodes that feed your SamplerCustomAdvanced, so the
benchmark runs exactly what your generation runs and you enter these settings once. Probes use the same code path
as SamplerCustom (`sample_custom`) and run only the first sigmas. The noise seed does not change timings, so the
benchmark uses a random one. `cfg` is still set on this node (it normally comes from your guider node), and the
node does not read your LoRAs: the sigmas you connect must match the LoRA you use.

#### Outputs

| Output | Description |
|---|---|
| `report` | Human-readable report, written in **Markdown** (the table of every size with its time, VRAM and RAM, plus the notes). Connect it to a text preview node that renders Markdown; it is also displayed as plain text on the node. |
| `benchmark_json` | Full details: probes, attention timings, cost model, predictions. Useful for bug reports. |

#### Reading the report

The report is Markdown, written for everyone, and it is read from top to bottom:

1. **Your result**: the model file name, your GPU and VRAM (free VRAM once the models are unloaded, and what it was
   before the test), and the RAM at start.
2. **Speed and memory by resolution**: the main table, one row per size, with the time, a bar, the **VRAM** and **RAM**
   used, and a status. `measured` means it was run on your GPU, `estimated` means it was predicted. `not run (VRAM)`
   or `not run (RAM)` means it would not fit: its time is a prediction, marked `≈` and drawn with `░` instead of `█`.
   - **VRAM**: the highest GPU memory in use during the test. It is high at small sizes because the GPU keeps as
     many weights as fit. For sizes not run, `≈` is the weights kept resident plus the estimated activations
     (theory, conservative), never above your GPU's VRAM: `(full)` means the size needs more than the GPU has.
   - **RAM**: the system RAM the test took. For sizes not run, `≈` is a prediction from the measured sizes.
   - **measured** means a real probe ran at this size. **estimated** means it was predicted from measured sizes; raise
     `step_max_duration` or `benchmark_max_duration`, or narrow the range, to measure them.
3. **Why the test stopped**: the reason in plain words.
4. **What to know**: short tips and limits.
5. **Technical details**: the full table (with the same VRAM and RAM columns), measurements and guard values, in a
   code block, for bug reports.

The report does not recommend a size: read the table and choose the resolution whose time and memory suit you.

#### Tips

- Set `cfg` to the value of your real generation and connect the same `sigmas` / `sampler`. The benchmark does not detect LoRAs.
- To focus on a range, set `min_mp` and `max_mp` (e.g. `1.0` to `2.0`). Fewer probes means a shorter run.
- If the benchmark reports a performance cliff, Windows + NVIDIA probably spills into shared memory. Disable
  **CUDA - Sysmem Fallback Policy** in the NVIDIA Control Panel (*Prefer No Sysmem Fallback*) for honest results.

---

### Limitations

- **Not included:** text and reference encoding (Qwen3-VL), and loading models from disk.
- **Offloading is modelled, not measured.** When the weights do not fit in VRAM, the benchmark estimates the
  streaming time from the measured RAM -> GPU bandwidth. The probes do run through ComfyUI's own memory
  management, so sizes that were actually probed include whatever offloading ComfyUI does. Sizes that were not
  probed rely on the model, which assumes perfect overlap between transfers and compute.
- **Very large models** (e.g. 22 GB on a 12 GB card) are the hardest case for predictions. Check the
  `measured` sizes first.
- **Predictions above the native canvas** (about 1.03 MP) are beyond what H3 was trained on: quality is not guaranteed.
- **Duration:** the trained range is about 124 to 362 frames (5 to 15 s at 24 fps). Other durations work but are
  not validated.
- **Accuracy:** the cost model was validated on simulated GPUs, not on real hardware yet. Please report your
  results (with `benchmark_json`) so the model can be checked against real generations.

---

## Adding nodes

Each category of nodes is a sub-package of `h3_toolkit/` with a `nodes.py` that defines `NODE_CLASS_MAPPINGS` and
`NODE_DISPLAY_NAME_MAPPINGS`.

1. Create `h3_toolkit/<category>/` with an `__init__.py` and a `nodes.py`.
2. Add the category name to `CATEGORIES` in `h3_toolkit/__init__.py`.
3. Use `CATEGORY = "H3 Toolkit/<category>"` on the node classes, and a node id that is not used yet.
4. To show a text report on the node, return `{"ui": {"text": [report]}, "result": (...)}` and add the node id to
   `REPORT_NODES` in `js/h3_report.js`.

Keep the logic that does not need ComfyUI (maths, DSP) in plain modules, as `audio/dsp.py` and `benchmark/estimator.py`
do, so it can be tested without ComfyUI.

## Tests

```
python -m unittest discover -s tests -v
```

They need `numpy` and `scipy` (and `torch` for the node tests), but not ComfyUI. Two optional environment variables enable
the end-to-end RNNoise test: `H3_TEST_SPEECH_WAV` (a speech WAV file) and, if `pyrnnoise` is not installed,
`H3_TEST_PYRNNOISE_PATH` (a folder containing the `pyrnnoise` package).

---

## Files

```
__init__.py                       ComfyUI entry point (loads every category, registers the web extension)
js/h3_report.js                   displays the text report inside the nodes that return one
h3_toolkit/__init__.py            list of categories (CATEGORIES) and the loader that merges their nodes
h3_toolkit/benchmark/nodes.py     Hardware Info + Resolution Benchmark nodes, ladder logic and report
h3_toolkit/benchmark/estimator.py cost model (step time, memory, offloading), no ComfyUI dependency
h3_toolkit/benchmark/attention_bench.py  attention kernel timing across sequence lengths
h3_toolkit/benchmark/hardware.py  GPU / VRAM / RAM detection, bandwidth measurement
h3_toolkit/audio/nodes.py         Audio Enhance (Light) and (AI) nodes
h3_toolkit/audio/pipeline.py      the two enhancement pipelines and their report
h3_toolkit/audio/dsp.py           high-pass, spectral denoise, limiter, resample (NumPy / SciPy)
h3_toolkit/audio/loudness.py      ITU-R BS.1770-4 integrated loudness (LUFS)
h3_toolkit/audio/backends.py      optional neural denoisers (RNNoise, DeepFilterNet)
tests/test_audio.py               audio tests
```
