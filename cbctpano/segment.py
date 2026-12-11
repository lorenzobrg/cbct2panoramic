"""The 77-structure segmentation network (a full-resolution nnU-Net trained on ToothFairy3), loaded on demand.
It is a separate package; without it the tool works on scans that come with a segmentation."""
import os
from pathlib import Path


def load_segmenter(weights=None, model="two", device=None):
    """The network's Segmenter. weights: its weights folder (default: $CBCT2PANO_WEIGHTS, then the folder the
    network's package ships with)."""
    try:
        from cbctseg import Segmenter
        from cbctseg.pipeline import WEIGHTS
    except ImportError as e:
        raise RuntimeError(
            "The segmentation network is not installed: pass an existing segmentation with --seg."
        ) from e
    weights = Path(weights or os.environ.get("CBCT2PANO_WEIGHTS") or WEIGHTS)
    if not weights.is_dir():
        raise RuntimeError(f"segmentation weights not found in {weights}: pass --weights or set CBCT2PANO_WEIGHTS")
    return Segmenter(weights, str(device) if device is not None else None, model=model)
