"""Panoramic of every scan of a set, with one line of statistics per scan (stats.jsonl).

    sweep.py tf3 <ToothFairy3 dir> <predictions dir> <out dir>     # imagesTr + predicted segmentations
    sweep.py dicom <dir> <out dir>                                 # */*/0/0/volume.dcm + volume_seg.nii.gz
"""
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from cbctpano import panoramic

kind = sys.argv[1]
if kind == "tf3":
    root, pred, out = (Path(a) for a in sys.argv[2:5])
    jobs = [(p.name[:-12], p, pred / p.name.replace("_0000.nii.gz", ".nii.gz"), "raw")
            for p in sorted((root / "imagesTr").glob("*_0000.nii.gz"))]
    jobs += [(p.name[:-12], p, pred / p.name.replace("_0000.nii.gz", ".nii.gz"), "raw")
             for p in sorted((root / "imagesTs").glob("ToothFairy3R_*_0000.nii.gz"))]
    styles = ("xray", "slice")
else:
    root, out = Path(sys.argv[2]), Path(sys.argv[3])
    jobs = [(f"{f.parts[-5]}_{f.parts[-4][:8]}", f, f.with_name("volume_seg.nii.gz"), "header")
            for f in sorted(root.glob("*/*/0/0/volume.dcm"))]
    styles = ("xray",)
out.mkdir(parents=True, exist_ok=True)


def wait_for_memory(scan, minutes=15):
    """On a shared workstation, do not start a scan the free memory cannot hold: wait, then give up on it."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(scan))
    reader.ReadImageInformation()
    need = 3e9 + 8 * float(np.prod(reader.GetSize()))
    for _ in range(minutes * 2):
        free = next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        if free > need:
            return
        time.sleep(30)
    raise MemoryError(f"skipped: {need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB available")


done = {json.loads(l)["name"] for l in open(out / "stats.jsonl")} if (out / "stats.jsonl").exists() else set()
with open(out / "stats.jsonl", "a") as log:
    for name, scan, seg, orientation in jobs:
        if name in done:
            continue
        try:
            wait_for_memory(scan)
            img = sitk.ReadImage(str(scan))
            p = panoramic(img, sitk.ReadImage(str(seg)), styles=styles, orientation=orientation)
            for k in styles:
                Image.fromarray(p.images[k]).save(out / f"{name}_{k}.png")
            Image.fromarray(p.overlay()).save(out / f"{name}_overlay.jpg", quality=85)
            rec = dict(name=name, shape=list(p.labels.shape), size=list(img.GetSize()),
                       spacing=[round(v, 3) for v in img.GetSpacing()], **p.info)
        except Exception as e:
            rec = dict(name=name, error=repr(e), tb=traceback.format_exc()[-600:])
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec)[:200], flush=True)
