"""ComfyUI node: a video of a 360-degree turn -> one mosaic image of its views (IMAGE in -> IMAGE out)."""

import logging

import torch
import torch.nn.functional as F

from . import mosaic

log = logging.getLogger("H3Toolkit.video")

CATEGORY = "H3 Toolkit/video"


class MiniMaxH3VideoMosaic:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The video as a batch of frames, e.g. the output of Load Video. Its frames "
                                                "should cover one full turn of the camera."}),
                "grid": (list(mosaic.GRID_PRESETS), {"default": "3x3",
                         "tooltip": "Rows x columns of the sheet. 3x3 gives 9 views, one every 40 degrees. The views are "
                                    "read left to right, top to bottom, in the order of the turn."}),
                "tile_size": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 8,
                              "tooltip": "Longest side of each view, in pixels. The frame aspect ratio is kept. "
                                         "The sheet is grid x tile size, e.g. 3x3 with 512 gives about 1536 x 864 for 16:9."}),
                "sharpness_window": ("INT", {"default": 3, "min": 0, "max": 10, "step": 1,
                                     "tooltip": "Frames searched on each side of a view's target frame. The sharpest "
                                                "well-exposed frame in that window is kept, so blurred frames during the "
                                                "turn are avoided. A view moves by at most window x 360 / total frames degrees. "
                                                "0 = use the exact evenly spaced frames."}),
            },
            "optional": {
                "prompt": ("STRING", {"multiline": True, "default": "",
                           "tooltip": "Optional. Only for scene details the images do not make clear (the shape of an "
                                      "object, a material...). It is added to the description output."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("mosaic", "description")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Samples evenly spaced frames of a short video of a camera turning on the spot, and tiles them into one "
                   "sheet to use as a single reference image. The description output explains the layout, with your "
                   "prompt appended if given. No model is needed.")

    def run(self, images, grid, tile_size, sharpness_window=3, prompt=""):
        rows, cols = mosaic.parse_grid(grid)
        n_views = rows * cols
        total = int(images.shape[0])
        window = int(sharpness_window)

        def quality(i):
            gray = mosaic.luminance(images[i].float().cpu().numpy())
            return mosaic.sharpness(gray), mosaic.exposure_ok(gray)

        indices = mosaic.select_views(total, n_views, window, quality)

        frames = images[indices]  # [N, H, W, C]
        _, height, width, _ = frames.shape
        th, tw = mosaic.tile_size(height, width, int(tile_size))

        x = frames.permute(0, 3, 1, 2).float()  # [N, C, H, W]
        if (th, tw) != (height, width):
            x = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False, antialias=True)
        tiles = x.clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()  # [N, th, tw, C]

        sheet = mosaic.compose(tiles, rows, cols)
        out = torch.from_numpy(sheet).float().unsqueeze(0)  # [1, rows*th, cols*tw, C]

        sheet_h, sheet_w = sheet.shape[:2]
        report = self._report(grid, total, indices, (th, tw), (sheet_h, sheet_w), window)
        log.info("\n%s", report)
        return {"ui": {"text": [report]}, "result": (out, mosaic.describe(rows, cols, prompt))}

    @staticmethod
    def _report(grid, total, indices, tile, sheet, window):
        lines = [
            "Grid {}: {} views from {} frames".format(grid, len(indices), total),
            "Frames used: {}".format(", ".join(str(i) for i in indices)),
            "Each view: {}x{} px, sheet: {}x{} px (width/height {:.2f})".format(
                tile[1], tile[0], sheet[1], sheet[0], sheet[1] / sheet[0]),
        ]
        if window > 0 and total > 1:
            lines.append("Sharpest well-exposed frame searched within +/-{} frames of each view "
                         "(a view moves by at most {:.1f} degrees)".format(window, window * 360.0 / total))
        if total == 1:
            lines.append("Warning: the input has a single frame, so every view is the same image. Connect the video.")
        for issue in mosaic.reference_issues(sheet[0], sheet[1]):
            lines.append("Warning, MiniMax H3 reference limit: " + issue)
        return "\n".join(lines)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3VideoMosaic": MiniMaxH3VideoMosaic,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3VideoMosaic": "MiniMax H3 Video Mosaic",
}
