"""Generate the files in example_workflows/ (ComfyUI workflow JSON, "UI" format).

    python scripts/generate_example_workflows.py

The workflows are built from a small description (nodes + links) so the link ids and slot indexes always stay
consistent. Only connection inputs are listed in each node's `inputs` (the legacy layout every ComfyUI frontend
accepts); widgets are filled from `widgets_values`, in the order of the node definition.
"""

import json
import os
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "example_workflows")

HF = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/"
MODELS = {
    "unet": ("minimax_h3_fl2va_pruned_int8_convrot.safetensors", HF + "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "diffusion_models"),
    "clip": ("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", HF + "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "text_encoders"),
    "vae_video": ("minimax_h3_video_vae_fp16.safetensors", HF + "vae/minimax_h3_video_vae_fp16.safetensors", "vae"),
    "vae_audio": ("minimax_h3_audio_vae_fp32.safetensors", HF + "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"),
    "lora": ("minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
             "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "loras"),
}

PROMPT = ("A handheld shot of a lighthouse keeper climbing a spiral staircase at dusk, warm lantern light, dust in the "
          "air, shallow depth of field, cinematic.\n\n"
          "Audio: footsteps echoing on metal stairs, wind howling outside, a low ambient drone.")

# --- node catalogue: connection inputs (name, type, optional) and outputs (name, type), in definition order ---
SPECS = {
    "UNETLoader": ([], [("MODEL", "MODEL")]),
    "CLIPLoader": ([], [("CLIP", "CLIP")]),
    "VAELoader": ([], [("VAE", "VAE")]),
    "LoraLoaderModelOnly": ([("model", "MODEL", False)], [("MODEL", "MODEL")]),
    "MiniMaxH3ImageToVideo": ([("clip", "CLIP", False), ("vae", "VAE", False), ("first_frame", "IMAGE", True),
                               ("last_frame", "IMAGE", True)],
                              [("positive", "CONDITIONING"), ("LATENT", "LATENT")]),
    "RandomNoise": ([], [("NOISE", "NOISE")]),
    "BasicGuider": ([("model", "MODEL", False), ("conditioning", "CONDITIONING", False)], [("GUIDER", "GUIDER")]),
    "KSamplerSelect": ([], [("SAMPLER", "SAMPLER")]),
    "BasicScheduler": ([("model", "MODEL", False)], [("SIGMAS", "SIGMAS")]),
    "SamplerCustomAdvanced": ([("noise", "NOISE", False), ("guider", "GUIDER", False), ("sampler", "SAMPLER", False),
                               ("sigmas", "SIGMAS", False), ("latent_image", "LATENT", False)],
                              [("output", "LATENT"), ("denoised_output", "LATENT")]),
    "VAEDecode": ([("samples", "LATENT", False), ("vae", "VAE", False)], [("IMAGE", "IMAGE")]),
    "VAEDecodeAudio": ([("samples", "LATENT", False), ("vae", "VAE", False)], [("AUDIO", "AUDIO")]),
    "CreateVideo": ([("images", "IMAGE", False), ("audio", "AUDIO", True)], [("VIDEO", "VIDEO")]),
    "SaveVideo": ([("video", "VIDEO", False)], []),
    "LoadAudio": ([], [("AUDIO", "AUDIO")]),
    "LoadVideo": ([], [("VIDEO", "VIDEO")]),
    "GetVideoComponents": ([("video", "VIDEO", False)], [("images", "IMAGE"), ("audio", "AUDIO"), ("fps", "FLOAT")]),
    "PreviewImage": ([("images", "IMAGE", False)], []),
    "PreviewAny": ([("source", "STRING", False)], []),
    "MiniMaxH3VideoMosaic": ([("images", "IMAGE", False)], [("mosaic", "IMAGE"), ("description", "STRING")]),
    "PreviewAudio": ([("audio", "AUDIO", False)], []),
    "Note": ([], []),
    "MiniMaxH3AudioEnhanceLight": ([("audio", "AUDIO", False)], [("audio", "AUDIO"), ("report", "STRING")]),
    "MiniMaxH3AudioEnhanceAI": ([("audio", "AUDIO", False)], [("audio", "AUDIO"), ("report", "STRING")]),
    "MiniMaxH3HardwareInfo": ([("model", "MODEL", True)], [("hardware_info", "STRING")]),
    "MiniMaxH3ResolutionBenchmark": ([("model", "MODEL", False), ("positive", "CONDITIONING", False),
                                      ("latent", "LATENT", False), ("sampler", "SAMPLER", False),
                                      ("sigmas", "SIGMAS", False), ("negative", "CONDITIONING", True),
                                      ("vae", "VAE", True)],
                                     [("report", "STRING"), ("benchmark_json", "STRING")]),
}
OURS = {"MiniMaxH3AudioEnhanceLight", "MiniMaxH3AudioEnhanceAI", "MiniMaxH3HardwareInfo", "MiniMaxH3ResolutionBenchmark",
        "MiniMaxH3VideoMosaic"}


class Workflow:
    def __init__(self):
        self.nodes, self.links, self.groups = [], [], []
        self._nid = 0
        self._lid = 0

    def add(self, type_, pos, size, widgets=None, title=None, model=None, color=None, mode=0):
        self._nid += 1
        ins, outs = SPECS[type_]
        node = {
            "id": self._nid, "type": type_, "pos": list(pos), "size": list(size), "flags": {}, "order": 0, "mode": mode,
            "inputs": [dict(name=n, type=t, link=None, **({"shape": 7} if opt else {})) for n, t, opt in ins],
            "outputs": [{"name": n, "type": t, "links": []} for n, t in outs],
            "properties": {"Node name for S&R": type_},
            "widgets_values": widgets if widgets is not None else [],
        }
        if type_ not in OURS and type_ != "Note":
            node["properties"]["cnr_id"] = "comfy-core"
        if model:
            name, url, directory = MODELS[model]
            node["properties"]["models"] = [{"name": name, "url": url, "directory": directory}]
        if title:
            node["title"] = title
        if color:
            node["color"], node["bgcolor"] = color
        for i, o in enumerate(node["outputs"]):
            o["slot_index"] = i
        self.nodes.append(node)
        return node

    def link(self, src, src_slot, dst, dst_name):
        dst_slot = next(i for i, s in enumerate(dst["inputs"]) if s["name"] == dst_name)
        src_type = src["outputs"][src_slot]["type"]
        assert dst["inputs"][dst_slot]["type"] == src_type, (src["type"], dst["type"], dst_name)
        assert dst["inputs"][dst_slot]["link"] is None, (dst["type"], dst_name)
        self._lid += 1
        self.links.append([self._lid, src["id"], src_slot, dst["id"], dst_slot, src_type])
        src["outputs"][src_slot]["links"].append(self._lid)
        dst["inputs"][dst_slot]["link"] = self._lid

    def group(self, title, bounding, color="#3f789e"):
        self.groups.append({"id": len(self.groups) + 1, "title": title, "bounding": list(bounding), "color": color,
                            "font_size": 24, "flags": {}})

    def _toposort(self):
        by_id = {n["id"]: n for n in self.nodes}
        deps = {n["id"]: set() for n in self.nodes}
        for _, a, _, b, _, _ in self.links:
            deps[b].add(a)
        done, order = set(), []
        while len(order) < len(self.nodes):
            ready = sorted(i for i in deps if i not in done and deps[i] <= done)
            assert ready, "cycle in workflow"
            for i in ready:
                done.add(i)
                order.append(i)
        for k, i in enumerate(order):
            by_id[i]["order"] = k

    def save(self, filename):
        self._toposort()
        data = {
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, "ComfyUI-H3-Toolkit/" + filename)),
            "revision": 0,
            "last_node_id": self._nid, "last_link_id": self._lid,
            "nodes": self.nodes, "links": self.links, "groups": self.groups,
            "config": {}, "extra": {"ds": {"scale": 0.7, "offset": [60, 60]}}, "version": 0.4,
        }
        os.makedirs(OUT, exist_ok=True)
        path = os.path.join(OUT, filename)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print("wrote", os.path.relpath(path, ROOT), "({} nodes, {} links)".format(len(self.nodes), len(self.links)))


NOTE_COLOR = ("#432", "#653")
OURS_COLOR = ("#323", "#535")  # purple: the nodes of this toolkit stand out


# widgets of the nodes of this toolkit, in INPUT_TYPES order
def finishing(sample_rate):
    return [True, -16.0, 18.0, True, -1.0, sample_rate]  # normalize, target_lufs, max_gain_db, limiter, ceiling_db, rate


def light_widgets(highpass=70.0, denoise=0.3, percentile=10.0):
    return [highpass, denoise] + finishing("keep") + [percentile]


def ai_widgets(strength=1.0, highpass=60.0):
    return ["rnnoise", strength, highpass] + finishing("48000")


# the model / conditioning chain shared by the generation and benchmark workflows
def build_generation_chain(w, x0=0, y0=0):
    n = {}
    n["unet"] = w.add("UNETLoader", (x0, y0), (420, 90), [MODELS["unet"][0], "default"], "Diffusion model", "unet")
    n["lora"] = w.add("LoraLoaderModelOnly", (x0, y0 + 140), (420, 90), [MODELS["lora"][0], 1.0],
                      "Turbo LoRA (8 steps, bypass it for the full model)", "lora")
    n["clip"] = w.add("CLIPLoader", (x0, y0 + 290), (420, 120), [MODELS["clip"][0], "minimax", "default"],
                      "Text encoder", "clip")
    n["vae"] = w.add("VAELoader", (x0, y0 + 470), (420, 70), [MODELS["vae_video"][0]], "Video VAE", "vae_video")
    n["avae"] = w.add("VAELoader", (x0, y0 + 590), (420, 70), [MODELS["vae_audio"][0]], "Audio VAE", "vae_audio")
    n["i2v"] = w.add("MiniMaxH3ImageToVideo", (x0 + 470, y0 + 20), (460, 330), [PROMPT, 1344, 768, 124],
                     "Prompt, size and length")
    n["sampler"] = w.add("KSamplerSelect", (x0 + 470, y0 + 400), (300, 70), ["res_multistep"])
    n["sched"] = w.add("BasicScheduler", (x0 + 470, y0 + 520), (300, 120), ["simple", 8, 1.0])
    w.link(n["unet"], 0, n["lora"], "model")
    w.link(n["clip"], 0, n["i2v"], "clip")
    w.link(n["vae"], 0, n["i2v"], "vae")
    w.link(n["lora"], 0, n["sched"], "model")
    return n


def audio_enhance_workflow():
    w = Workflow()
    note = w.add("Note", (0, -230), (560, 200), [
        "MiniMax H3 Toolkit: audio enhance, A/B comparison.\n\n"
        "1. Pick a clip in Load Audio (a soundtrack from a generated video works best).\n"
        "2. Run. Play the original, the Light result and the AI result and compare.\n\n"
        "Light needs no extra package. AI needs: python -m pip install pyrnnoise --no-deps\n"
        "(with the portable build: python_embeded\\python.exe -m pip install ...).\n"
        "In a real workflow, put one of these nodes right after VAE Decode Audio."], "Read me", color=NOTE_COLOR)
    load = w.add("LoadAudio", (0, 40), (340, 130), ["example.wav", None, None], "Soundtrack to clean")
    orig = w.add("PreviewAudio", (420, -230), (340, 90), [None], "Original")
    light = w.add("MiniMaxH3AudioEnhanceLight", (420, 40), (420, 560), light_widgets(), color=OURS_COLOR)
    ai = w.add("MiniMaxH3AudioEnhanceAI", (420, 700), (420, 560), ai_widgets(), color=OURS_COLOR)
    p_light = w.add("PreviewAudio", (900, 40), (340, 90), [None], "Light result")
    p_ai = w.add("PreviewAudio", (900, 700), (340, 90), [None], "AI result")
    w.link(load, 0, orig, "audio")
    w.link(load, 0, light, "audio")
    w.link(load, 0, ai, "audio")
    w.link(light, 0, p_light, "audio")
    w.link(ai, 0, p_ai, "audio")
    w.save("H3_Toolkit_audio_enhance_compare.json")


def video_mosaic_workflow():
    w = Workflow()
    w.add("Note", (0, -250), (560, 200), [
        "MiniMax H3 Toolkit: video mosaic.\n\n"
        "1. Pick a short video of the camera turning on the spot in Load Video (by default the clip goes from the "
        "start view to the end view, e.g. 0 to 270 degrees; turn on loop for a full 360 turn).\n"
        "2. Set the grid (2x2 by default), the rotation in degrees and the sharpness window, then run.\n"
        "3. Use the mosaic image as the reference for MiniMax H3 instead of the video.\n"
        "The description output explains the layout. Needs no model."], "Read me", color=NOTE_COLOR)
    load = w.add("LoadVideo", (0, 40), (340, 130), ["example.mp4", None], "Turn video (360 degrees)")
    comps = w.add("GetVideoComponents", (420, 40), (280, 110), [], "Frames")
    # grid, tile_size, sharpness_window, rotation_degrees, loop
    mosaic = w.add("MiniMaxH3VideoMosaic", (760, 40), (320, 260), ["2x2", 512, 3, 270, False], color=OURS_COLOR)
    prev = w.add("PreviewImage", (1140, 40), (460, 460), [], "Mosaic (reference image)")
    desc = w.add("PreviewAny", (760, 300), (320, 150), [], "Description")
    w.link(load, 0, comps, "video")
    w.link(comps, 0, mosaic, "images")
    w.link(mosaic, 0, prev, "images")
    w.link(mosaic, 1, desc, "source")
    w.save("H3_Toolkit_video_mosaic.json")


def benchmark_workflow():
    w = Workflow()
    n = build_generation_chain(w)
    w.add("Note", (0, -300), (900, 250), [
        "MiniMax H3 Toolkit: resolution benchmark.\n\n"
        "The benchmark runs REAL sampling steps with the exact model, sampler and sigmas you connect, so rebuild here "
        "what your generation uses: same model (LoRAs included), same prompt/refs, same sampler and scheduler.\n"
        "Adjust the prompt, size and length (they give the aspect ratio and the duration), then run. It takes a few "
        "minutes (benchmark_max_duration). The report appears in the node.\n\n"
        "Connect the video VAE to include the decode time. allow_offload is on: up to 2 probes measure sizes that "
        "need RAM offloading (see the README)."], "Read me", color=NOTE_COLOR)
    bench = w.add("MiniMaxH3ResolutionBenchmark", (1010, 20), (700, 760),
                  # cfg, min_mp, max_mp, precision, step_max_duration, benchmark_max_duration,
                  # ref_image_scaling, max_vram_pct, allow_offload
                  [1.0, 0.2, 2.0, "standard", 300.0, 900.0, "auto", 95, True], color=OURS_COLOR)
    w.link(n["lora"], 0, bench, "model")
    w.link(n["i2v"], 0, bench, "positive")
    w.link(n["i2v"], 1, bench, "latent")
    w.link(n["sampler"], 0, bench, "sampler")
    w.link(n["sched"], 0, bench, "sigmas")
    w.link(n["vae"], 0, bench, "vae")
    w.group("Same model, conditioning and sampler as your generation", (-20, -20, 970, 700))
    w.save("H3_Toolkit_resolution_benchmark.json")


def generation_workflow():
    w = Workflow()
    n = build_generation_chain(w, y0=0)
    n["noise"] = w.add("RandomNoise", (470, 690), (300, 100), [0, "randomize"])
    n["guider"] = w.add("BasicGuider", (800, 400), (240, 60))
    n["sca"] = w.add("SamplerCustomAdvanced", (1080, 20), (260, 130), title="Sampler")
    n["dec_v"] = w.add("VAEDecode", (1380, 20), (200, 50), title="VAE Decode (video)")
    n["dec_a"] = w.add("VAEDecodeAudio", (1380, 120), (200, 50), title="VAE Decode Audio")
    n["enh"] = w.add("MiniMaxH3AudioEnhanceLight", (1380, 220), (420, 560), light_widgets(), color=OURS_COLOR)
    n["video"] = w.add("CreateVideo", (1840, 20), (260, 130), [24, 8, "sRGB"])
    n["save"] = w.add("SaveVideo", (2140, 20), (520, 520), ["video/H3_Toolkit", "auto", "auto"])
    w.add("Note", (0, -300), (900, 250), [
        "MiniMax H3 Toolkit: generation with audio enhance.\n\n"
        "A plain MiniMax H3 generation (text to video; connect images to first_frame / last_frame for image to video) "
        "where the soundtrack goes through MiniMax H3 Audio Enhance (Light) before the video is built.\n\n"
        "To use the neural denoiser instead, replace the node with MiniMax H3 Audio Enhance (AI) (plugged the same way). "
        "To skip the cleaning, bypass the node (Ctrl+B): the audio passes through untouched.\n"
        "To find the right resolution for your GPU, run H3_Toolkit_resolution_benchmark first."],
        "Read me", color=NOTE_COLOR)
    w.link(n["lora"], 0, n["guider"], "model")
    w.link(n["i2v"], 0, n["guider"], "conditioning")
    w.link(n["noise"], 0, n["sca"], "noise")
    w.link(n["guider"], 0, n["sca"], "guider")
    w.link(n["sampler"], 0, n["sca"], "sampler")
    w.link(n["sched"], 0, n["sca"], "sigmas")
    w.link(n["i2v"], 1, n["sca"], "latent_image")
    w.link(n["sca"], 0, n["dec_v"], "samples")
    w.link(n["vae"], 0, n["dec_v"], "vae")
    w.link(n["sca"], 0, n["dec_a"], "samples")
    w.link(n["avae"], 0, n["dec_a"], "vae")
    w.link(n["dec_a"], 0, n["enh"], "audio")
    w.link(n["dec_v"], 0, n["video"], "images")
    w.link(n["enh"], 0, n["video"], "audio")
    w.link(n["video"], 0, n["save"], "video")
    w.save("H3_Toolkit_generation_with_audio_enhance.json")


if __name__ == "__main__":
    audio_enhance_workflow()
    benchmark_workflow()
    generation_workflow()
    video_mosaic_workflow()
