"""ComfyUI node: a video of a camera turning on the spot -> one mosaic image of its views (IMAGE in -> IMAGE out)."""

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
                "images": ("IMAGE", {"tooltip": "The frames of the video: the images output of Get Video Components (after "
                                                "Load Video). The first frame is the start view, the last one the end view."}),
                "grid": (list(mosaic.GRID_PRESETS), {"default": "2x2",
                         "tooltip": "Rows x columns of the sheet. 2x2 gives 4 views: with a 270 degree turn, 0, 90, 180 and "
                                    "270 degrees. The views are read left to right, top to bottom, in the order of the turn."}),
                "tile_size": ("INT", {"default": 1024, "min": 64, "max": 2048, "step": 8,
                              "tooltip": "Set it to the width of your video (e.g. 864 for 0.4 MP, 1336 for 1 MP), so each view "
                                         "keeps all the detail. A smaller value downscales the views and loses detail; a "
                                         "larger one changes nothing, the node never upscales. The sheet is grid x tile size."}),
                "sharpness_window": ("INT", {"default": 3, "min": 0, "max": 10, "step": 1,
                                     "tooltip": "Frames searched on each side of a view's target frame. The sharpest "
                                                "well-exposed frame in that window is kept, so blurred frames during the "
                                                "turn are avoided. A view moves by at most window x degrees per frame. "
                                                "0 = use the exact evenly spaced frames. Start-to-end mode keeps the first "
                                                "and last frames exact."}),
                "rotation_degrees": ("INT", {"default": 270, "min": 30, "max": 720, "step": 10,
                                     "tooltip": "Total angle the camera turns during the clip, e.g. 270 for 0 to 270 degrees. "
                                                "Used to report the approximate angle of each view and the blur margin."}),
                "loop": ("BOOLEAN", {"default": False,
                         "tooltip": "Off: the clip goes from the start view to the end view (e.g. 0 to 270 degrees), the first "
                                    "and last frames are used exactly. On: one full 360 degree turn that comes back to the "
                                    "start view, the last frame is dropped because it repeats the first."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("mosaic", "description")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Samples frames of a short video of a camera turning on the spot, and tiles them into one sheet to use "
                   "as a single reference image. Start-to-end turns (e.g. 0 to 270 degrees) keep the first and last frames. "
                   "The description output explains the layout. No model is needed.")

    def run(self, images, grid, tile_size, sharpness_window=3, rotation_degrees=270, loop=False):
        rows, cols = mosaic.parse_grid(grid)
        n_views = rows * cols
        total = int(images.shape[0])
        window = int(sharpness_window)
        loop = bool(loop)

        def quality(i):
            gray = mosaic.luminance(images[i].float().cpu().numpy())
            return mosaic.sharpness(gray), mosaic.exposure_ok(gray)

        indices = mosaic.select_views(total, n_views, window, quality, loop=loop)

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
        report = self._report(grid, total, indices, (th, tw), (sheet_h, sheet_w), window,
                              float(rotation_degrees), loop)
        log.info("\n%s", report)
        return {"ui": {"text": [report]}, "result": (out, mosaic.describe(rows, cols))}

    @staticmethod
    def _report(grid, total, indices, tile, sheet, window, rotation, loop):
        angles = mosaic.view_angles(indices, total, rotation, loop)
        mode = "full 360 turn (loop)" if loop else "start to end, {:g} degrees".format(rotation)
        lines = [
            "Grid {}: {} views from {} frames, {}".format(grid, len(indices), total, mode),
            "Frames used: {}".format(", ".join(str(i) for i in indices)),
            "Approximate view angles: {} degrees (constant turn speed assumed)".format(
                ", ".join("{:.0f}".format(a) for a in angles)),
            "Each view: {}x{} px, sheet: {}x{} px (width/height {:.2f})".format(
                tile[1], tile[0], sheet[1], sheet[0], sheet[1] / sheet[0]),
        ]
        if window > 0 and total > 1:
            lines.append("Sharpest well-exposed frame searched within +/-{} frames of each view "
                         "(a view moves by at most {:.1f} degrees)".format(
                             window, window * mosaic.degrees_per_frame(total, rotation, loop)))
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
