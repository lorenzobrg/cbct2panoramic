"""Segment every ToothFairy3 scan (train + test) with cbctseg (two networks, default cleaning).
ToothFairy3 arrays are already in the training layout: orientation="raw". Skips scans already done."""
import sys
import time
from pathlib import Path

import SimpleITK as sitk
import torch

from cbctseg import Segmenter

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
files = sorted(src.glob("images*/*_0000.nii.gz"))
print(f"{len(files)} scans", flush=True)
if not torch.cuda.is_available():
    sys.exit("CUDA not available on this node")
model = Segmenter(device="cuda")
for i, f in enumerate(files, 1):
    out = dst / f.name.replace("_0000.nii.gz", ".nii.gz")
    if out.exists():
        continue
    t0 = time.time()
    try:
        seg, t = model.segment(sitk.ReadImage(str(f)), "raw")
        tmp = out.with_name(out.name + ".tmp.nii.gz")
        sitk.WriteImage(seg, str(tmp), useCompression=True)
        tmp.rename(out)
        print(f"[{i}/{len(files)}] {out.name} net={t['total']:.1f}s total={time.time() - t0:.1f}s", flush=True)
    except Exception as e:
        print(f"[{i}/{len(files)}] FAILED {f.name}: {e!r}", flush=True)
print("done", flush=True)
