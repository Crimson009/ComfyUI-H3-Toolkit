"""MiniMax H3 Toolkit: a suite of ComfyUI nodes for MiniMax H3 workflows.

Layout: one sub-package per category of nodes, each with a `nodes.py` that defines
NODE_CLASS_MAPPINGS and NODE_DISPLAY_NAME_MAPPINGS.

To add a category:
  1. create `h3_toolkit/<category>/` with an `__init__.py` and a `nodes.py`;
  2. add its name to CATEGORIES below.

A category that fails to import (missing dependency, bug) is logged and skipped, the others still load.
"""

import importlib
import logging

log = logging.getLogger("H3Toolkit")

CATEGORIES = (
    "benchmark",  # hardware info + resolution benchmark
    "audio",      # soundtrack enhancement
    "video",      # 360-degree turn video -> mosaic reference image
)


def load_nodes():
    """Import every category and merge their node mappings."""
    classes, names = {}, {}
    for category in CATEGORIES:
        try:
            module = importlib.import_module("{}.{}.nodes".format(__name__, category))
        except Exception:
            log.exception("H3 Toolkit: category '%s' failed to load and was skipped", category)
            continue
        for key, cls in module.NODE_CLASS_MAPPINGS.items():
            if key in classes:
                log.warning("H3 Toolkit: duplicate node id '%s' in category '%s', ignored", key, category)
                continue
            classes[key] = cls
            names[key] = module.NODE_DISPLAY_NAME_MAPPINGS.get(key, key)
    return classes, names
