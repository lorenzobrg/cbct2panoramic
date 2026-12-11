"""The 77-class CBCT segmentation network (the cbctseg package), loaded on demand."""
import os
from pathlib import Path


def load_segmenter(weights=None, model="two", device=None):
    """A cbctseg.Segmenter. weights: folder with structures/, rest/, single/ (default: $CBCTSEG_WEIGHTS, then the
    folder cbctseg ships with)."""
    try:
        from cbctseg import Segmenter
        from cbctseg.pipeline import WEIGHTS
    except ImportError as e:
        raise RuntimeError(
            "The segmentation network is not installed. Install cbctseg (github.com/lorenzobrg/tf3-cbct-seg), or "
            "pass an existing segmentation with --seg."
        ) from e
    weights = Path(weights or os.environ.get("CBCTSEG_WEIGHTS") or WEIGHTS)
    if not weights.is_dir():
        raise RuntimeError(f"segmentation weights not found in {weights}: pass --weights or set CBCTSEG_WEIGHTS")
    return Segmenter(weights, str(device) if device is not None else None, model=model)
