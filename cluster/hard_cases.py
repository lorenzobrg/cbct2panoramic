"""Synthetic hard cases cut out of one full scan: missing jaws, no teeth, partial fields of view.

    hard_cases.py <scan> <segmentation> <out dir>      (ToothFairy3 layout: orientation raw)
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from cbctpano import labels as L
from cbctpano import panoramic

img = sitk.ReadImage(sys.argv[1])
out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
sp = img.GetSpacing()
vol = sitk.GetArrayFromImage(img).astype(np.float32)
seg = sitk.GetArrayFromImage(sitk.ReadImage(sys.argv[2])).astype(np.uint8)
g = L.GROUP_OF[seg]
teeth = np.isin(g, [L.TOOTH_UP, L.TOOTH_LOW, L.PULP_UP, L.PULP_LOW, L.METAL])
Z, Y, X = seg.shape
zs = np.flatnonzero((g == L.TOOTH_UP).any((1, 2)))
zl = np.flatnonzero((g == L.TOOTH_LOW).any((1, 2)))
zmid = int((np.median(zs) + np.median(zl)) / 2)


def keep(mask):
    s = seg.copy()
    s[~mask] = 0
    return s


cases = {
    "01 full scan": (vol, seg),
    "02 no teeth segmented": (vol, keep(~teeth)),
    "03 upper jaw only (scan cut below it)": (vol[:zmid], seg[:zmid]),
    "04 lower jaw only (scan cut above it)": (vol[zmid:], seg[zmid:]),
    "05 upper jaw only, no teeth segmented": (vol[:zmid], keep(~teeth)[:zmid]),
    "06 upper jawbone label only": (vol[:zmid], keep(g == L.MAXILLA)[:zmid]),
    "07 lower jaw only, no teeth segmented": (vol[zmid:], keep(~teeth)[zmid:]),
    "08 teeth only (no bone labels)": (vol, keep(teeth)),
    "09 alveolar canals only": (vol, keep(g == L.CANAL)),
    "10 right half of the scan": (vol[:, :, X // 2:], seg[:, :, X // 2:]),
    "11 left half of the scan": (vol[:, :, :X // 2], seg[:, :, :X // 2]),
    "12 front third of the scan": (vol[:, :Y // 3], seg[:, :Y // 3]),
    "13 left molars block": (vol[:, Y // 3:, :X // 3 + 20], seg[:, Y // 3:, :X // 3 + 20]),
    "14 upper right quadrant": (vol[:zmid, :, X // 2:], seg[:zmid, :, X // 2:]),
}


def image(a):
    i = sitk.GetImageFromArray(np.ascontiguousarray(a))
    i.SetSpacing(sp)
    return i


report = {}
for k, (v, s) in cases.items():
    slug = k.split(" ")[0]
    try:
        p = panoramic(image(v), image(s), orientation="raw")
        Image.fromarray(p.images["xray"]).save(out / f"{slug}_xray.png")
        Image.fromarray(p.overlay()).save(out / f"{slug}_overlay.jpg", quality=85)
        report[k] = dict(shape=list(p.labels.shape), **{a: b for a, b in p.info.items()})
    except Exception as e:
        report[k] = dict(error=repr(e))
    print(k, "|", json.dumps(report[k])[:220], flush=True)
json.dump(report, open(out / "report.json", "w"), indent=1)
