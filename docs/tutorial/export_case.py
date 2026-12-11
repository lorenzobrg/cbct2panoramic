"""Exports everything the 3D tutorial shows for one scan: meshes of the segmented structures, three slices of the
scan, the biting ends of the teeth, the arch curve, the focal surface and slab, cross-sections across the arch and
the panoramic itself.

    export_case.py <ToothFairy3 name> <slug> "<title>" "<one-line description>"

The page shows two scans, with the slugs "regular" and "open". The dataset folder comes from $TOOTHFAIRY3 (it must
hold imagesTr/ and the segmentations in pred/). Needs scikit-image besides the package's own dependencies.

Mesh coordinates are scan millimetres (x, y, z) minus c0; everything the algorithm builds is in head-frame
coordinates q = R (p - c0)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from cbctpano import labels as L
from cbctpano import panoramic
from cbctpano.geometry import extract_points, occlusal_tilt, rotate
from cbctpano.pipeline import ARCH_WEIGHT

name, slug, title, blurb = sys.argv[1:5]
root = os.environ["TOOTHFAIRY3"].rstrip("/") + "/"
out = Path(__file__).parent / "data" / slug
out.mkdir(parents=True, exist_ok=True)
sub = "Tr" if Path(f"{root}imagesTr/{name}_0000.nii.gz").exists() else "Ts"
img = sitk.ReadImage(f"{root}images{sub}/{name}_0000.nii.gz")
seg_img = sitk.ReadImage(f"{root}pred/{name}.nii.gz")
sx, sy, sz = img.GetSpacing()
seg = sitk.GetArrayFromImage(seg_img).astype(np.uint8)
vol = sitk.GetArrayFromImage(img).astype(np.float32)
dev = torch.device("cpu")

pano = panoramic(img, seg_img, orientation="raw", device=dev, crop=False, pixel=0.2)
flat = panoramic(img, seg_img, orientation="raw", device=dev, crop=False, pixel=0.2, tilt=False)
g = pano.geometry
R, c0 = g.R, g.c0
meta = dict(name=name, title=title, blurb=blurb, spacing=[sx, sy, sz], R=R.tolist(), c0=c0.tolist(),
            info={k: v for k, v in pano.info.items() if isinstance(v, (int, float, str))})

# ------------------------------------------------------------------------------------------------- panoramics
Image.fromarray(pano.images["xray"]).save(out / "pano.jpg", quality=92)
Image.fromarray(pano.overlay()).save(out / "pano_overlay.jpg", quality=90)
Image.fromarray(flat.images["xray"]).save(out / "pano_as_scanned.jpg", quality=90)
meta["pano"] = dict(width=pano.labels.shape[1], height=pano.labels.shape[0], pixel=pano.pixel)

# ------------------------------------------------------------------------------- arch, focal surface and slab
tr = g.trough
meta["arch"] = dict(step=g.arch.step, xy=np.round(g.arch.xy, 3).tolist(), normal=np.round(g.arch.normal, 4).tolist(),
                    length=g.arch.length)
meta["z_range"] = list(g.z_range)
meta["trough"] = dict(s0=tr.s0, z0=tr.z0, cell=tr.cell, shape=list(tr.D.shape),
                      D=np.round(tr.D.numpy(), 2).ravel().tolist(), W=np.round(tr.W.numpy(), 2).ravel().tolist())

# ------------------------------------------------------------------------- biting ends and the evidence for the arch
pts = extract_points(seg, (sz, sy, sx), dev)
log = {}
ab, n_teeth = occlusal_tilt(pts, log=log)
meta["tips"] = [dict(tooth=t["tooth"], capped=t["capped"], p=(np.array(t["xyz"]) - c0).round(2).tolist())
                for t in log.get("tips", [])]
meta["plane"] = dict(a=float(ab[0]), b=float(ab[1]), teeth=n_teeth)
q = rotate(pts.xyz - torch.as_tensor(c0, dtype=torch.float32), R.T)
aw = torch.zeros(16)
for grp, v in ARCH_WEIGHT.items():
    aw[grp] = v
w = (aw[pts.group] * pts.weight).numpy()
xy = q[:, :2].numpy()
lo, hi = np.floor(xy[w > 0].min(0)) - 4, np.ceil(xy[w > 0].max(0)) + 4
nx, ny = int(hi[0] - lo[0]) * 2, int(hi[1] - lo[1]) * 2  # 0.5 mm cells
H, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[nx, ny], range=[[lo[0], hi[0]], [lo[1], hi[1]]], weights=w)
H = gaussian_filter(H, 0.8)
a = np.clip(H / np.percentile(H[H > 0], 97), 0, 1) ** 0.6
rgba = np.zeros((ny, nx, 4), np.uint8)  # rows: frame y (front to back), columns: frame x
rgba[..., :3] = (88, 196, 221)
rgba[..., 3] = (a.T * 235).astype(np.uint8)
Image.fromarray(rgba).save(out / "evidence.png")
meta["evidence"] = dict(x0=float(lo[0]), x1=float(hi[0]), y0=float(lo[1]), y1=float(hi[1]))

# ------------------------------------------------------------------------------------------------------ slices
grp = L.GROUP_OF[seg]
teeth = np.argwhere((grp == L.TOOTH_UP) | (grp == L.TOOTH_LOW))
cz, cy, cx = (teeth.mean(0) if len(teeth) else np.array(seg.shape) / 2).astype(int)
lo_v, hi_v = np.percentile(vol[::4, ::4, ::4], [1, 99.9])


def grey(a2):
    return (np.clip((a2 - lo_v) / (hi_v - lo_v), 0, 1) ** 0.8 * 255).astype(np.uint8)


Z, Y, X = vol.shape
Image.fromarray(grey(vol[cz])).save(out / "slice_axial.jpg", quality=88)
Image.fromarray(grey(vol[:, cy])).save(out / "slice_coronal.jpg", quality=88)
Image.fromarray(grey(vol[:, :, cx])).save(out / "slice_sagittal.jpg", quality=88)
meta["slices"] = dict(size=[X * sx, Y * sy, Z * sz], at=[cx * sx, cy * sy, cz * sz])

# ------------------------------------------------------------------------------- cross-sections across the arch
half, px, every, sheet_rows = 20.0, 0.25, 2.0, 3
zs = torch.arange(g.z_range[0], g.z_range[1], px)
ds = torch.arange(-half, half, px)
s_at = np.arange(every / 2, g.arch.length, every)
vt = torch.from_numpy(vol)[None, None]
scale = torch.tensor([2 / (sx * (X - 1)), 2 / (sy * (Y - 1)), 2 / (sz * (Z - 1))])
sheet = []
for s in s_at:
    bxy, nrm = g.arch.at(np.array([s]))
    zz, dd = torch.meshgrid(zs, ds, indexing="ij")
    qq = torch.stack([bxy[0, 0] + dd * nrm[0, 0], bxy[0, 1] + dd * nrm[0, 1], zz], -1).float()
    grid = ((rotate(qq, R) + torch.as_tensor(c0, dtype=torch.float32)) * scale - 1)[None, None]
    sec = F.grid_sample(vt, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0].numpy()
    inside = (grid[0, 0].abs() <= 1).all(-1).numpy()
    sheet.append(np.where(inside, grey(sec), 0).astype(np.uint8))
cols = int(np.ceil(len(sheet) / sheet_rows))  # a grid of tiles, so that no side exceeds what a GPU texture allows
sheet += [np.zeros_like(sheet[0])] * (cols * sheet_rows - len(sheet))
Image.fromarray(np.concatenate([np.concatenate(sheet[r * cols:(r + 1) * cols], 1) for r in range(sheet_rows)], 0)).save(
    out / "sections.jpg", quality=88)
meta["sections"] = dict(s=s_at.tolist(), half=half, count=len(s_at), cols=cols, rows=sheet_rows, width=len(ds),
                        height=len(zs))
del vt

# ------------------------------------------------------------------------------------------------------ meshes


def mesh(mask, step, sigma=0.9):
    """Smoothed surface of a binary mask taken every `step` voxels. Vertices in scan mm minus c0, (x, y, z)."""
    idx = np.argwhere(mask)
    if len(idx) < 30:
        return None
    a0 = np.maximum(idx.min(0) - 4 * step, 0)
    a1 = np.minimum(idx.max(0) + 4 * step + 1, mask.shape)
    crop = mask[a0[0]:a1[0]:step, a0[1]:a1[1]:step, a0[2]:a1[2]:step].astype(np.float32)
    crop = np.pad(gaussian_filter(crop, sigma), 1)
    if crop.max() < 0.5:
        return None
    v, f, _, _ = marching_cubes(crop, 0.5)
    v = (v - 1) * step + a0  # voxel (z, y, x)
    return (v[:, ::-1] * np.array([sx, sy, sz]) - c0).astype(np.float32), f.astype(np.uint32)


def save(key, parts, colour, opacity):
    parts = [p for p in parts if p is not None]
    if not parts:
        return
    verts, faces, n = [], [], 0
    for v, f in parts:
        verts.append(v)
        faces.append(f + n)
        n += len(v)
    v, f = np.concatenate(verts), np.concatenate(faces)
    v.tofile(out / f"{key}.pos.bin")
    f.tofile(out / f"{key}.idx.bin")
    meta["meshes"].append(dict(key=key, vertices=len(v), triangles=len(f), colour=colour, opacity=opacity))
    print(key, len(v), "vertices", len(f), "triangles", flush=True)


meta["meshes"] = []
fine = max(1, int(round(0.3 / min(sx, sy, sz))))
save("mandible", [mesh(seg == 1, 2 * fine)], "#c9d2df", 0.22)
save("maxilla", [mesh(seg == 2, 2 * fine)], "#c9d2df", 0.14)
save("teeth_upper", [mesh(seg == i, fine) for i in range(11, 29)], "#f1ead6", 1.0)
save("teeth_lower", [mesh(seg == i, fine) for i in range(31, 49)], "#f1ead6", 1.0)
save("pulps", [mesh(seg == i, fine, 0.6) for i in [50, *range(111, 149)]], "#fc6255", 1.0)
save("canals", [mesh(np.isin(seg, [3, 4]), fine, 0.7), mesh(np.isin(seg, [103, 104, 105]), fine, 0.6)], "#ff9f43", 1.0)
save("metal", [mesh(np.isin(seg, [8, 9, 10]), fine, 0.7)], "#9fb0c8", 1.0)
save("sinuses", [mesh(np.isin(seg, [5, 6]), 2 * fine)], "#7f8ea3", 0.10)

json.dump(meta, open(out / "meta.json", "w"))
print("done", slug, {k: round(v, 2) if isinstance(v, float) else v for k, v in meta["info"].items()})
