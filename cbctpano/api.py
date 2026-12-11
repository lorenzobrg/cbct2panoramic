"""One call from a scan to its panoramic images."""
import json
import time
from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk
import torch

from .pipeline import STYLES, Geometry, build_geometry, render
from .tone import GAMMA, SHARPEN, crop_box, overlay, to_display

# Voxel layout of the ToothFairy3 label set (the one the segmentation network works in): axes towards the patient's Right, Posterior,
# Inferior. The panoramic geometry assumes it: rows go down, the arch opens backwards, left and right are known.
LAYOUT = "RPI"
EXTENSIONS = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd")


def read_scan(path):
    """A volume file, or a folder holding one DICOM series."""
    path = str(path)
    if not any(path.endswith(e) for e in EXTENSIONS) and not path.endswith(".dcm"):
        ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(path)
        if not ids:
            raise ValueError(f"no DICOM series in {path}")
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(path, ids[0]))
        return reader.Execute()
    return sitk.ReadImage(path)


def _to_device(image, device, slices=32):
    """The scan as a float32 tensor on the device, converted a few slices at a time: the host never holds a
    second, float copy of a large volume."""
    view = sitk.GetArrayViewFromImage(image)
    volume = torch.empty(view.shape, dtype=torch.float32, device=device)
    for a in range(0, view.shape[0], slices):
        volume[a:a + slices] = torch.from_numpy(view[a:a + slices].astype(np.float32)).to(device)
    return volume


@dataclass
class Panoramic:
    images: dict            # style -> (H, W) uint8 (or uint16) array
    labels: np.ndarray      # (H, W) uint8 ToothFairy3 ids seen through the slab (pulp > canal > tooth > bone)
    geometry: Geometry
    pixel: float            # mm per pixel, both directions
    origin: tuple           # (s, z) in mm of pixel (column 0, row 0)
    info: dict = field(default_factory=dict)

    def overlay(self, style=None):
        """RGB image: the structures coloured over the panoramic."""
        gray = self.images[style or next(iter(self.images))]
        return overlay(gray if gray.dtype == np.uint8 else (gray >> 8).astype(np.uint8), self.labels)

    def to_scan(self, col, row, depth=None):
        """Scan position (x, y, z in mm along the canonical array axes) of panoramic pixels. depth: mm from the arch
        curve along the ray; default: on the focal surface."""
        return self.geometry.to_scan(self.origin[0] + np.asarray(col, float) * self.pixel,
                                     self.origin[1] + np.asarray(row, float) * self.pixel, depth)

    def geometry_dict(self):
        """Everything needed to map pixels to the scan, as plain lists (for JSON)."""
        g = self.geometry
        r = lambda a, n=3: np.round(np.asarray(a, float), n).tolist()
        return {
            "about": "pixel (col, row) -> s = origin_s + col * pixel, z = origin_z + row * pixel (mm). The ray of "
                     "that pixel is q(d) = (arch(s) + d * normal(s), z) in the head frame, sampled for d in "
                     "[D - W, D + W] (focal surface and half thickness, bilinear on the trough grid). Scan position "
                     "in mm along the canonical array axes (x, y, z; layout RPI): p = q @ R + c0.",
            "pixel": self.pixel, "origin_s": self.origin[0], "origin_z": self.origin[1],
            "shape": list(next(iter(self.images.values())).shape), "layout": LAYOUT,
            "R": r(g.R, 6), "c0": r(g.c0), "arch_step": g.arch.step, "arch_xy": r(g.arch.xy),
            "arch_normal": r(g.arch.normal, 4),
            "trough": {"s0": g.trough.s0, "z0": g.trough.z0, "cell": g.trough.cell,
                       "D": r(g.trough.D.cpu().numpy(), 2), "W": r(g.trough.W.cpu().numpy(), 2)},
            "info": self.info,
        }


def panoramic(image, seg=None, *, styles=("xray",), jaw="both", pixel=None, orientation="header", device=None,
              segmenter=None, tilt=True, pitch=None, min_slab=8.0, slice_mm=1.5, sharpen=None, window=None, gamma=None, bits=8,
              crop=True):
    """Panoramic images of a CBCT scan.

    image: SimpleITK image. seg: its segmentation (SimpleITK label image on the same grid, ToothFairy3 ids), or None
    to compute it with `segmenter` (from segment.load_segmenter; one is created when missing).
    styles: any of "xray", "mean", "mip", "slice". jaw: "both", "upper" or "lower".
    tilt: level the bite (occlusal plane) whatever the head's position in the scanner. pitch: degrees of chin-down
    tip added after that; the default, 8, gives the gentle smile of a conventional panoramic, 0 a flat bite line.
    With tilt=False (the head as it sat in the scanner) and with one jaw only, the default pitch is 0.
    pixel: mm per pixel (default: 0.2, or the scan's finest spacing when that is smaller). orientation: "header" trusts the file's orientation,
    "raw" takes the array as stored (ToothFairy3 files, already in the right layout but with headers that lie).
    Returns a Panoramic."""
    t0 = time.perf_counter()
    for k in styles:
        if k not in STYLES:
            raise ValueError(f"unknown style {k!r}, choose from {STYLES}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    info = {}
    if seg is None:
        if segmenter is None:
            from .segment import load_segmenter
            segmenter = load_segmenter(device=device)
        seg, t = segmenter.segment(image, orientation)
        info["segmentation_s"] = round(t["total"], 2)
    if seg.GetSize() != image.GetSize():
        raise ValueError(f"segmentation size {seg.GetSize()} differs from the scan's {image.GetSize()}")
    if orientation == "header":
        seg = sitk.Image(seg)
        seg.CopyInformation(image)  # same grid: never let a rounding difference between two headers reorient one
        image, seg = sitk.DICOMOrient(image, LAYOUT), sitk.DICOMOrient(seg, LAYOUT)
    elif orientation != "raw":
        raise ValueError("orientation must be 'header' or 'raw'")
    spacing = image.GetSpacing()[::-1]
    labels = np.array(sitk.GetArrayViewFromImage(seg), dtype=np.uint8)
    t1 = time.perf_counter()
    geom = build_geometry(labels, spacing, device, jaw=jaw, tilt=tilt, min_slab=min_slab, pitch=pitch)
    t2 = time.perf_counter()
    volume = _to_device(image, device)
    floor = float(volume.min())
    volume -= floor
    pixel = float(pixel or min(0.2, min(spacing)))
    raw, valid, lab = render(volume, spacing, geom, pixel=pixel, styles=styles, slice_mm=slice_mm,
                             seg=torch.from_numpy(labels).to(device))
    r0, r1, c0, c1 = crop_box(valid) if crop else (0, valid.shape[0], 0, valid.shape[1])
    images = {}
    for k in styles:
        win = None if window is None else (window[0] - floor, window[1] - floor)
        images[k] = to_display(raw[k][r0:r1, c0:c1], valid[r0:r1, c0:c1], pixel,
                               sharpen=SHARPEN[k] if sharpen is None else sharpen, window=win,
                               gamma=GAMMA[k] if gamma is None else gamma, bits=bits)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t3 = time.perf_counter()
    info.update(geom.info, geometry_s=round(t2 - t1, 2), render_s=round(t3 - t2, 2), total_s=round(t3 - t0, 2),
                device=str(device), jaw=jaw)
    return Panoramic(images, lab[r0:r1, c0:c1].cpu().numpy(), geom, pixel,
                     (float(c0 * pixel), float(geom.z_range[0] + r0 * pixel)), info)


def save_geometry(pano, path):
    with open(path, "w") as f:
        json.dump(pano.geometry_dict(), f)
