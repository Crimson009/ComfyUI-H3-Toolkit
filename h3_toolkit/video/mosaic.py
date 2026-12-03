"""Pure NumPy helpers for the video mosaic node: no ComfyUI / torch imports.

A video of a camera turning on the spot is sampled at N evenly spaced frames (one view every 360 / N degrees),
then the views are tiled in reading order (left to right, top to bottom) into one reference image.
"""

import numpy as np

# Limits of the MiniMax H3 reference images (width and height in [256, 5760], ratio width/height in [0.4, 2.5]).
H3_REF_MIN_SIDE = 256
H3_REF_MAX_SIDE = 5760
H3_REF_MIN_RATIO = 0.4
H3_REF_MAX_RATIO = 2.5

# Grid presets as "rows x cols". Asymmetric grids of 16:9 views can exceed the H3 ratio limit: the report warns.
GRID_PRESETS = ("2x2", "3x3", "4x4", "2x3", "3x2", "3x4", "4x3")

DESCRIPTION_BASE = (
    "A single reference image: a {rows}x{cols} grid of {views} views of the same scene, shot from one fixed point "
    "while the camera turns a full 360 degrees. Read the grid left to right, top to bottom: the views follow the rotation."
)


def parse_grid(grid):
    """'3x3' -> (3, 3), returned as (rows, cols)."""
    try:
        rows, cols = (int(v) for v in str(grid).lower().split("x"))
    except ValueError as exc:
        raise ValueError("grid must look like '3x3', got {!r}".format(grid)) from exc
    if rows < 1 or cols < 1:
        raise ValueError("grid needs at least one row and one column, got {!r}".format(grid))
    return rows, cols


def view_indices(total_frames, n_views):
    """Frame index of each view, evenly spaced over the whole clip.

    The clip is treated as one full turn: the last view stops one step before the end, so the first and last
    views are not duplicates when the video loops back to its starting point.
    """
    if total_frames < 1:
        raise ValueError("the video has no frames")
    if n_views < 1:
        raise ValueError("n_views must be at least 1")
    return [i * total_frames // n_views for i in range(n_views)]


# Mean luminance (0..1) outside this range means a frame is too dark or overexposed.
EXPOSURE_RANGE = (0.08, 0.92)


def luminance(frame):
    """Luminance [H, W] of a frame [H, W, C] with values in 0..1 (Rec. 709 weights)."""
    if frame.shape[-1] < 3:
        return frame[..., 0].astype(np.float32)
    return (0.2126 * frame[..., 0] + 0.7152 * frame[..., 1] + 0.0722 * frame[..., 2]).astype(np.float32)


def sharpness(gray):
    """Variance of the Laplacian: high for crisp edges and fine texture, low for a blurred frame."""
    if min(gray.shape) < 3:
        return 0.0
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    return float(lap.var())


def exposure_ok(gray):
    low, high = EXPOSURE_RANGE
    return low <= float(gray.mean()) <= high


def select_views(total_frames, n_views, window, quality):
    """Frame index of each view: the sharpest frame within +/- window frames of its evenly spaced target.

    quality(i) -> (sharpness, exposure_ok) for frame i. The views stay in order and no frame is used twice. A frame
    with bad exposure is only picked when every frame of its window is badly exposed. window = 0 gives view_indices.
    """
    targets = view_indices(total_frames, n_views)
    if window <= 0:
        return targets

    cache = {}

    def score(i):
        if i not in cache:
            cache[i] = quality(i)
        return cache[i]

    chosen = []
    for target in targets:
        first = chosen[-1] + 1 if chosen else 0  # stay after the previous view
        lo = max(target - window, first)
        hi = min(target + window, total_frames - 1)
        if lo > hi:  # the previous view took the room: nearest frame still in order
            lo = hi = min(max(target, first), total_frames - 1)
        candidates = list(range(lo, hi + 1))
        well_exposed = [i for i in candidates if score(i)[1]]
        pool = well_exposed or candidates
        chosen.append(max(pool, key=lambda i: score(i)[0]))
    return chosen


def tile_size(height, width, max_side):
    """(tile_height, tile_width) keeping the frame aspect ratio, longest side = max_side. Never upscales."""
    scale = min(1.0, max_side / max(height, width))
    return max(1, round(height * scale)), max(1, round(width * scale))


def compose(tiles, rows, cols):
    """Tile views given in reading order: [rows * cols, th, tw, C] -> one sheet [rows * th, cols * tw, C]."""
    n, th, tw, channels = tiles.shape
    if n != rows * cols:
        raise ValueError("expected {} tiles for a {}x{} grid, got {}".format(rows * cols, rows, cols, n))
    sheet = tiles.reshape(rows, cols, th, tw, channels).transpose(0, 2, 1, 3, 4)
    return sheet.reshape(rows * th, cols * tw, channels)


def reference_issues(height, width):
    """Problems that would make the sheet refused as a MiniMax H3 reference image. Empty list = fine."""
    issues = []
    if min(height, width) < H3_REF_MIN_SIDE or max(height, width) > H3_REF_MAX_SIDE:
        issues.append("sides must be between {} and {} px, got {}x{}".format(
            H3_REF_MIN_SIDE, H3_REF_MAX_SIDE, width, height))
    ratio = width / height
    if not H3_REF_MIN_RATIO <= ratio <= H3_REF_MAX_RATIO:
        issues.append("width/height ratio must be between {} and {}, got {:.2f}".format(
            H3_REF_MIN_RATIO, H3_REF_MAX_RATIO, ratio))
    return issues


def describe(rows, cols, prompt=""):
    """Text for the STRING output: the description of the sheet, followed by the user's scene details if any."""
    text = DESCRIPTION_BASE.format(rows=rows, cols=cols, views=rows * cols)
    prompt = (prompt or "").strip()
    if prompt:
        text += " Scene details: " + prompt
    return text
