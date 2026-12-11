import argparse
import sys
from pathlib import Path

import SimpleITK as sitk
from PIL import Image

from .api import EXTENSIONS, panoramic, read_scan, save_geometry
from .pipeline import STYLES


def stem(path):
    name = Path(path).name
    for ext in EXTENSIONS:
        if name.endswith(ext):
            name = name[:-len(ext)]
            break
    return name[:-5] if name.endswith("_0000") else name


def find_scans(path):
    """A file, every volume file of a folder, or the folder itself when it holds a DICOM series."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise SystemExit(f"{path} does not exist")
    files = sorted(p for p in path.iterdir() if p.name.endswith(EXTENSIONS))
    return files or [path]


def find_seg(seg, scan, many):
    if seg is None:
        return None
    if seg.is_file() and not many:
        return seg
    if seg.is_dir():
        for name in (f"{stem(scan)}.nii.gz", f"{stem(scan)}_seg.nii.gz", scan.name):
            if (seg / name).is_file():
                return seg / name
    raise SystemExit(f"no segmentation for {scan.name} in {seg}")


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="cbct2pano",
        description="Panoramic image from a CBCT scan. The scan is segmented into 77 structures and the "
                    "panoramic is built around them: every tooth, pulp and canal is inside the sampled slab.")
    p.add_argument("input", type=Path, help="a scan (.nii.gz, .nii, .mha, .nrrd), a DICOM folder, or a folder of scans")
    p.add_argument("output", type=Path, nargs="?", help="output .png (one scan) or folder (default: <scan>_pano.png "
                                                         "in the current folder)")
    p.add_argument("--style", default="xray", help=f"one or more of {', '.join(STYLES)} (comma separated) or 'all'. "
                   "xray (default): focus-weighted average, radiograph look; mean: plain ray-sum; mip: maximum "
                   "intensity; slice: thin curved section through the pulps")
    p.add_argument("--jaw", choices=["both", "upper", "lower"], default="both",
                   help="both (default), or one jaw only, straightened in its own occlusal frame")
    p.add_argument("--seg", type=Path, help="existing segmentation (file, or folder with one file per scan) instead "
                                            "of running the network")
    p.add_argument("--save-seg", action="store_true", help="also write the segmentation (<output>_seg.nii.gz)")
    p.add_argument("--overlay", action="store_true", help="also write the panoramic with the structures in colour")
    p.add_argument("--labels", action="store_true", help="also write the 2D label map (PNG holding the label ids)")
    p.add_argument("--geometry", action="store_true", help="also write the pixel-to-scan mapping (JSON)")
    p.add_argument("--pixel", type=float, help="pixel size in mm (default: 0.2, or the scan's finest voxel spacing if smaller)")
    p.add_argument("--slab", type=float, default=8.0, help="minimum slab thickness in mm (default 8); the slab is "
                                                           "always thick enough to hold teeth, pulps and canals")
    p.add_argument("--slice-thickness", type=float, default=1.5, help="thickness in mm of the 'slice' style")
    p.add_argument("--pitch", type=float, metavar="DEG",
                   help="degrees by which the head is tipped chin-down after its bite is levelled: 8 (default) gives "
                        "the gentle smile of a conventional panoramic, 0 a flat bite line (0 is the default with "
                        "--jaw upper/lower and with --no-tilt)")
    p.add_argument("--no-tilt", action="store_true", help="show the head as it sat in the scanner: no levelling, "
                                                          "and no pitch unless --pitch is given")
    p.add_argument("--sharpen", type=float, help="unsharp-mask amount (default: 0.8 xray, 0.5 mean, 0 mip and slice)")
    p.add_argument("--window", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="intensity window in scan units (default: automatic)")
    p.add_argument("--gamma", type=float, help="display gamma; below 1 brightens soft tissue (default: 1, 1.6 for mip)")
    p.add_argument("--bits", type=int, choices=[8, 16], default=8, help="PNG bit depth")
    p.add_argument("--orientation", choices=["header", "raw"], default="header",
                   help="header (default): orient the scan by its file header; raw: use the array as stored "
                        "(ToothFairy3 files)")
    p.add_argument("--weights", type=Path, help="segmentation weights folder (default: $CBCT2PANO_WEIGHTS or the network's own)")
    p.add_argument("--seg-model", choices=["two", "one"], default="two", help="segmentation with two networks (default) or one (~2x faster)")
    p.add_argument("--device", help="cuda (default when available) or cpu")
    args = p.parse_args(argv)

    styles = STYLES if args.style == "all" else tuple(s.strip() for s in args.style.split(","))
    bad = [s for s in styles if s not in STYLES]
    if bad:
        p.error(f"unknown style {bad[0]!r}: choose from {', '.join(STYLES)}, or all")
    scans = find_scans(args.input)
    many = len(scans) > 1
    out = args.output
    if out is None:
        out = Path("panoramics") if many else Path(f"{stem(scans[0])}_pano.png")
    if many or (out.suffix.lower() != ".png"):
        out.mkdir(parents=True, exist_ok=True)

    segmenter = None
    failed = 0
    for scan in scans:
        base = (out / f"{stem(scan)}_pano") if out.is_dir() else out.with_suffix("")
        try:
            image = read_scan(scan)
            seg_path = find_seg(args.seg, scan, many)
            seg = sitk.ReadImage(str(seg_path)) if seg_path else None
            if seg is None and segmenter is None:
                from .segment import load_segmenter
                segmenter = load_segmenter(args.weights, args.seg_model, args.device)
            if seg is None:
                seg, _ = segmenter.segment(image, args.orientation)
            if args.save_seg:
                sitk.WriteImage(seg, f"{base}_seg.nii.gz", useCompression=True)
            pano = panoramic(image, seg, styles=styles, jaw=args.jaw, pixel=args.pixel, orientation=args.orientation,
                             device=args.device, tilt=not args.no_tilt, pitch=args.pitch, min_slab=args.slab,
                             slice_mm=args.slice_thickness, sharpen=args.sharpen, window=args.window,
                             gamma=args.gamma, bits=args.bits)
        except Exception as e:  # one bad scan must not stop a folder
            failed += 1
            print(f"{scan.name}: FAILED: {e}", file=sys.stderr)
            if not many:
                raise SystemExit(1)
            continue
        for k in styles:
            Image.fromarray(pano.images[k]).save(f"{base}.png" if len(styles) == 1 else f"{base}_{k}.png")
        if args.overlay:
            Image.fromarray(pano.overlay()).save(f"{base}_overlay.png")
        if args.labels:
            Image.fromarray(pano.labels).save(f"{base}_labels.png")
        if args.geometry:
            save_geometry(pano, f"{base}_geometry.json")
        h, w = pano.labels.shape
        i = pano.info
        cov = f", {100 * i['coverage']:.2f}% of teeth/pulps/canals in the slab" if "coverage" in i else ""
        print(f"{scan.name}: {w}x{h} px at {pano.pixel:g} mm, {i['total_s']:.1f} s on {i['device']}{cov}")
    if failed:
        raise SystemExit(f"{failed} of {len(scans)} scans failed")


if __name__ == "__main__":
    main()
