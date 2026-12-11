"""Renders the images of the README from ToothFairy3 training scans (public, CC BY-SA 4.0).

    python docs/make_figures.py <ToothFairy3 dir> <segmentations dir>

The segmentations are cbctseg's predictions, one <scan name>.nii.gz per scan."""
import sys
from pathlib import Path

import SimpleITK as sitk
from PIL import Image

from cbctpano import panoramic

root, pred = Path(sys.argv[1]), Path(sys.argv[2])
out = Path(__file__).parent


def render(name, **kw):
    image = sitk.ReadImage(str(root / "imagesTr" / f"ToothFairy3{name}_0000.nii.gz"))
    seg = sitk.ReadImage(str(pred / f"ToothFairy3{name}.nii.gz"))
    return panoramic(image, seg, orientation="raw", **kw)


def save(array, name):
    Image.fromarray(array).save(out / f"{name}.png", optimize=True)
    print(name, array.shape[:2], flush=True)


p = render("F_023", styles=("xray", "mean", "mip", "slice"))        # full dentition
for style, image in p.images.items():
    save(image, f"example_{style}")
save(p.overlay(), "example_overlay")

for jaw in ("both", "upper", "lower"):                              # mouth open, jaws shifted
    save(render("F_001", jaw=jaw).images["xray"], f"open_{jaw}")

for name, kw in (("flat", {}), ("pitch8", dict(pitch=8.0)), ("asscanned", dict(tilt=False))):
    save(render("P_037", **kw).images["xray"], f"level_{name}")     # head tipped 20 degrees in the scanner

for name in ("F_045", "F_066", "F_056", "P_506", "P_364", "S_0038"):  # what the tool has to cope with
    save(render(name).images["xray"], f"gallery_{name}")
