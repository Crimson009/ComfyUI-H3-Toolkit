"""Pure NumPy helpers for the video mosaic node: no ComfyUI / torch imports.

A video of a camera turning on the spot is sampled at N frames, then the views are tiled in reading order
(left to right, top to bottom) into one reference image. Two kinds of turn:
- start to end (default): the clip goes from the start view to the end view (e.g. 0 to 270 degrees). The first and
  last frames are used exactly, the others are spread evenly between them.
- full turn (loop): the clip is one 360 degree turn that comes back to the start view. The last frame is dropped,
  since it repeats the first one.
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
    "while the camera turns on the spot. Read the grid left to right, top to bottom: the views follow the rotation."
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


def view_indices(total_frames, n_views, loop=True):
    """Frame index of each view, evenly spaced over the clip.

    loop=True: one full turn back to the start. The clip is treated as a circle, so the last view stops one step
    before the end and does not repeat the first frame.
    loop=False: start to end. The first view is the first frame and the last view is the last frame.
    """
    if total_frames < 1:
        raise ValueError("the video has no frames")
    if n_views < 1:
        raise ValueError("n_views must be at least 1")
    if loop:
        return [i * total_frames // n_views for i in range(n_views)]
    if n_views == 1 or total_frames == 1:
        return [0] * n_views
    last = total_frames - 1
    return [i * last // (n_views - 1) for i in range(n_views)]


def turn_span(total_frames, loop=True):
    """Number of frame steps between the first and the last view of the clip."""
    return total_frames if loop else max(total_frames - 1, 1)


def view_angles(indices, total_frames, rotation_degrees, loop=True):
    """Approximate angle of each view from the start, assuming the camera turns at a constant speed."""
    span = turn_span(total_frames, loop)
    return [idx * rotation_degrees / span for idx in indices]


def degrees_per_frame(total_frames, rotation_degrees, loop=True):
    return rotation_degrees / turn_span(total_frames, loop)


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


def select_views(total_frames, n_views, window, quality, loop=True):
    """Frame index of each view: the sharpest frame within +/- window frames of its target frame.

    quality(i) -> (sharpness, exposure_ok) for frame i. The views stay in order and no frame is used twice. A frame
    with bad exposure is only picked when every frame of its window is badly exposed. In start-to-end mode the first
    and last views are kept exactly (window = 0 for them). window = 0 gives view_indices.
    """
    targets = view_indices(total_frames, n_views, loop)
    if window <= 0 or total_frames == 1:
        return targets

    cache = {}

    def score(i):
        if i not in cache:
            cache[i] = quality(i)
        return cache[i]

    chosen = []
    for i, target in enumerate(targets):
        if not loop and i in (0, n_views - 1):
            chosen.append(target)
            continue
        first = chosen[-1] + 1 if chosen else 0  # stay after the previous view
        # leave room for the views still to come, so that the last ones can keep their place
        last_allowed = max(0, total_frames - 1 - (n_views - 1 - i))
        lo = max(target - window, first)
        hi = min(target + window, last_allowed)
        if lo > hi:  # the previous view took the room: nearest frame still in order
            lo = hi = max(0, min(max(target, first), last_allowed))
        candidates = list(range(lo, hi + 1))
        well_exposed = [k for k in candidates if score(k)[1]]
        pool = well_exposed or candidates
        chosen.append(max(pool, key=lambda k: score(k)[0]))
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


def describe(rows, cols):
    """Text for the STRING output: what the sheet is and how to read it."""
    return DESCRIPTION_BASE.format(rows=rows, cols=cols, views=rows * cols)
