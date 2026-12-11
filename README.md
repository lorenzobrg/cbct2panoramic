# cbct2pano: panoramic images from CBCT scans

One command, one scan in, one panoramic image out. The scan is first segmented into 77 structures (teeth, pulps,
jawbones, alveolar canals, sinuses…) and the panoramic is built around what was found, so it works when a jaw is
missing, when there are no teeth, when the mouth is open and when only part of the arch is in the field of view.

![X-ray style](docs/example_xray.png)

```bash
cbct2pano scan.nii.gz                 # writes scan_pano.png
cbct2pano dicom_folder/ pano.png      # a DICOM series
cbct2pano scans/ panoramics/          # every scan of a folder
```

Every option only adds to this; none is needed.

![From the scan to the panoramic](docs/how_5_rays_unroll.gif)

This is version 6. It replaces the earlier single-file `cbct_panorama.py` (versions 2 to 5), which stays in the
git history. Nothing of it is kept: the method, the command and the Python interface are new.

## Install

```bash
git clone https://github.com/lorenzobrg/cbct2panoramic && cd cbct2panoramic
pip install torch            # the build for your GPU (CUDA or ROCm); the CPU build works too, slower
pip install .                # this package: the cbct2pano command and the cbctpano module
```

The segmentation network is a full-resolution nnU-Net trained on ToothFairy3 (77 structures). It is a separate
package and is **not public**: where it is installed, `cbct2pano scan.nii.gz` runs from the scan alone. Without it,
give the segmentation yourself:

```bash
cbct2pano scan.nii.gz --seg scan_seg.nii.gz
```

Any segmentation works if it uses the [ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) label ids and is on
the same grid as the scan. Not every structure is needed: teeth, canals or a jawbone are enough to build an image.

## Use

```bash
cbct2pano scan.nii.gz                         # X-ray style, both jaws, bite levelled and tipped 8° chin-down
cbct2pano scan.nii.gz out.png --style all     # out_xray.png, out_mean.png, out_mip.png, out_slice.png
cbct2pano scan.nii.gz --overlay --labels      # + structures in colour, + label map of the panoramic
cbct2pano scan.nii.gz --jaw lower             # one jaw only
cbct2pano scan.nii.gz --pitch 0               # flat bite line instead of the smile of a conventional panoramic
cbct2pano scans/ out/ --seg segmentations/    # a folder of scans with existing segmentations
cbct2pano ToothFairy3F_001_0000.nii.gz --orientation raw   # ToothFairy3 files (their header is not to be trusted)
```

For each scan the command prints the image size, the pixel size, the time taken and the share of tooth, pulp and
canal voxels inside the slab, for example
`scan.nii.gz: 1008x424 px at 0.2 mm, 1.1 s on cuda, 99.99% of teeth/pulps/canals in the slab`.

## What comes out

Default settings, six different scans. Left to right, top to bottom: a full dentition; bridges and implants; two
scans in which the network finds no natural tooth, only implants and prostheses; a lower jaw with few teeth; tilted
teeth and a bridge.

| | |
|---|---|
| ![](docs/gallery_F_045.png) | ![](docs/gallery_F_066.png) |
| ![](docs/gallery_F_056.png) | ![](docs/gallery_P_506.png) |
| ![](docs/gallery_P_364.png) | ![](docs/gallery_S_0038.png) |

## What you can rely on

- **Nothing important is left out.** The image is a slab of the scan seen along horizontal rays. The slab is made
  as thick as needed, where needed, for every tooth, pulp, alveolar, incisive and lingual canal, crown, bridge and
  implant to be inside it. The command prints the share of their voxels it holds (`100.00% of teeth/pulps/canals
  in the slab`). What can be left out is only stray segmentation, of three kinds. An isolated speck under 1 mm³ (a
  few voxels labelled as a tooth, centimetres away from it) is not allowed to thicken the slab. Nor is a small
  group of voxels (under 150 mm³, less than the smallest tooth) more than 12 mm off the focal surface: a streak
  labelled as a crown in the cheek would otherwise blur the whole image. And a small group that, seen from above,
  lies more than 25 mm outside the jaws is not allowed to stretch the image: in scans of the whole head the
  network labels bits of the ear region and of the spine as teeth. All are reported (`stray_mm3`) and count
  against the printed figure.
- **The geometry cannot break.** Image rows are parallel planes of the head, image columns are vertical planes
  across the arch. There is one arch curve for both jaws, so there is no seam where two reconstructions meet. Its
  curvature is bounded so that rays of neighbouring columns never cross inside the slab (no doubled or smeared
  anatomy).
- **Millimetres are true.** Vertical distances are exact. Horizontal distances are exact on the arch curve, at the
  height of the bite, and within a few percent on structures that sit a few millimetres in front of or behind it.
  Because the head is shown tipped, teeth at the sides of the arch lean in the image by up to the tip angle, as
  they do in a radiograph; `--pitch 0` shows them upright. Every pixel maps back to its exact place in the scan
  (`--geometry`, `to_scan`), whatever the view.
- **Orientation is standard.** The patient's right is on the left of the image, as in a radiograph. The bite plane
  is found from the biting ends of the teeth, levelled, and tipped 8° chin-down, the position of a patient in a
  panoramic machine, whatever the position of the head in the scanner.
- **The view does not change what is shown.** The arch curve and the places where the image ends are found on the
  levelled head. Tipping it (`--pitch`) or showing it as scanned (`--no-tilt`) only changes the direction it is
  looked at from.

## Styles

`--style xray` (default), `mean`, `mip`, `slice`, a comma-separated list, or `all`. They differ only in how the
samples along each ray become one pixel:

| Style | Pixel value | Look |
|---|---|---|
| `xray` | average over the slab, weighted towards the focal surface, lightly sharpened | radiograph: everything in the slab shows, teeth and pulps stay crisp |
| `mean` | plain average over the slab | classic ray-sum reconstruction, softer |
| `mip` | maximum over the slab | bright teeth, metal and cortical bone; pulps and canals mostly hidden |
| `slice` | thin curved section (1.5 mm) on the focal surface, which passes through the pulps | CT-like: sharpest pulps, canals and bone texture, but shows only what the surface cuts |

| | |
|---|---|
| ![xray](docs/example_xray.png) `xray` | ![mean](docs/example_mean.png) `mean` |
| ![mip](docs/example_mip.png) `mip` | ![slice](docs/example_slice.png) `slice` |

`--overlay` adds the same image with the structures in colour, which is also the quickest check that pulps and
canals are all there:

![overlay](docs/example_overlay.png)

## Levelling the bite

Heads sit differently in every scanner: over ToothFairy3 the bite plane is tipped anywhere between 15° one way and
8° the other. By default the head is levelled on its own bite plane and then tipped 8° chin-down, which gives the
upward-curved bite line of a conventional panoramic, wherever the head sat. Two options change this:

| | |
|---|---|
| ![default](docs/level_default.png) default: levelled, then tipped chin-down by 8° | ![flat](docs/level_flat.png) `--pitch 0`: levelled, flat bite line |
| ![as scanned](docs/level_asscanned.png) `--no-tilt`: as the head sat in the scanner (here tipped 20° the other way) | |

## One jaw at a time

With the mouth open, or the jaws shifted, the single arch curve runs midway between the two dental arches and each
jaw is seen slightly off its own axis. `--jaw upper` and `--jaw lower` build the panoramic around one jaw only,
levelled on that jaw's own occlusal plane and not tipped (`--pitch` still applies when given):

| | |
|---|---|
| ![both](docs/open_both.png) both jaws, mouth open | ![upper](docs/open_upper.png) `--jaw upper` |

## Options

| Option | Default | What it does |
|---|---|---|
| `--style` | `xray` | `xray`, `mean`, `mip`, `slice`, several separated by commas, or `all` (files get the style as suffix) |
| `--jaw` | `both` | `upper` or `lower`: one jaw only, in its own occlusal frame |
| `--seg FILE` | | use an existing segmentation (ToothFairy3 ids, same grid as the scan) instead of running the network; a folder when the input is a folder |
| `--save-seg` | | also write the segmentation computed by the network |
| `--overlay` | | also write the panoramic with the structures in colour |
| `--labels` | | also write the panoramic label map (PNG whose pixel values are the ToothFairy3 ids) |
| `--geometry` | | also write the pixel-to-scan mapping (JSON) |
| `--pixel MM` | 0.2 | pixel size (the scan's voxel size when that is smaller) |
| `--slab MM` | 8 | minimum slab thickness; it grows by itself where structures need more |
| `--slice-thickness MM` | 1.5 | thickness of the `slice` style |
| `--pitch DEG` | 8 | tip the head chin-down by this angle after levelling: 8 gives the gentle smile of a conventional panoramic, 0 a flat bite line (0 is the default with `--jaw upper`/`lower` and with `--no-tilt`) |
| `--no-tilt` | | show the head as it sat in the scanner: no levelling, no tipping |
| `--sharpen A` | per style | unsharp-mask amount (0 = off) |
| `--window LOW HIGH` | automatic | intensity window in scan units |
| `--gamma G` | 1 (1.6 for `mip`) | below 1 brightens soft tissue |
| `--bits` | 8 | 16 for a 16-bit PNG |
| `--orientation` | `header` | `raw` for files whose header is wrong but whose array is already in the ToothFairy3 layout (the ToothFairy3 files themselves) |
| `--weights DIR`, `--seg-model two\|one` | the network's own | segmentation weights folder (or `$CBCT2PANO_WEIGHTS`) and model |
| `--device` | `cuda` if available | `cpu` works too |

## From Python

```python
import SimpleITK as sitk
from cbctpano import panoramic

pano = panoramic(sitk.ReadImage("scan.nii.gz"), styles=("xray", "slice"))   # seg=... to reuse a segmentation
pano.images["xray"]            # (H, W) uint8
pano.labels                    # (H, W) ToothFairy3 ids seen through the slab
pano.overlay()                 # (H, W, 3) structures in colour
pano.to_scan(col, row)         # scan position (x, y, z in mm) of a pixel, on the focal surface
pano.info                      # coverage, tilt, timings
```

`to_scan` (and the `--geometry` file) maps any pixel back to the volume: use it to carry a 2D annotation into 3D.

## How it works

The animations show the scan of the first image; the last one is a scan with the mouth open, crowns, an implant and
missing molars.

**1. Structures.** A CBCT is a block of grey values. A neural network labels every voxel as one of 77 structures.
The label map becomes a cloud of points in millimetres: everything after this is geometry on those points, and the
grey values are only read again at the very end.

![The scan and its structures](docs/how_1_structures.gif)

**2. Head frame.** Each tooth gives one dot, its biting end. A plane is fitted through the dots of both jaws (the
bite plane), with a prior towards "no tilt" so that a few teeth in a row cannot tip the head over, and no roll when
the teeth are all on one side. The head is turned until that plane is level; this levelled head is where the arch
is looked for. It is then tipped 8° chin-down for the image. Without teeth the scanner's axes take the place of the
bite plane.

![Levelling the bite plane, then tipping it](docs/how_2_level.gif)

**3. Arch curve.** Seen from above, teeth, canals and lower jawbone form a horseshoe. A smooth open curve is fitted
through it (mean radius per degree around a centre, opened where the horseshoe is open, then relaxed onto the middle
of the evidence). Its ends are prolonged straight, up the rami and at most 35 mm past the last tooth or canal. Stray
fragments of segmentation are ignored. Where teeth and mandible leave the curve undetermined, it follows the upper
alveolar ridge instead, so an edentulous upper jaw alone is enough. There is one curve for both jaws. It is found
looking straight down on the bite plane, then carried, point for point, into the tipped view.

![One curve through the arch](docs/how_3_arch.gif)

**4. Focal surface and slab.** Around the curve every point has an arc length `s`, a height `z` and a depth `d`.
Two smooth fields over `(s, z)` are fitted: the focal surface `D` (green), pulled mostly by pulps and canals, then
by teeth, faintly by bone; and the half thickness `W` (yellow), the smallest smooth field that keeps every critical
point inside `[D − W, D + W]`. The surface leans with inclined teeth and shifts between the two arches, but each
pixel's ray stays horizontal: this is what lets jaws that do not line up share one image without artefacts.

![Coordinates, focal surface and slab](docs/how_4_surface_slab.gif)

**5. Fold guard.** If the slab would reach the centre of curvature of the arch somewhere (rays about to cross), the
curve is flattened and step 4 repeated.

**6. Rendering.** Through each point of the focal surface a horizontal ray crosses the slab. The scan is sampled
along it on the GPU (trilinear, half a voxel apart) and the samples are reduced to one pixel according to the
style. Unrolled, the painted surface is the panoramic: columns are millimetres along the arch, rows are millimetres
of height.

![Rays, then the unrolled image](docs/how_5_rays_unroll.gif)

The same rules on an open mouth with shifted jaws, crowns, an implant and missing molars:

![The same on an open mouth](docs/how_6_open_mouth.gif)

## Tested on

- ToothFairy3, all 556 distinct scans (segmented with the network, never with the reference labels): no failure; 524
  with 100% of teeth, pulps and canals in the slab, the lowest at 98.6%, always because stray segmentation far
  from the jaws was left out. The 50 test scans also from scan to segmentation to panoramic on a CUDA GPU.
- 108 clinical DICOM scans from other scanners (0.08–0.24 mm voxels, from a few teeth to the whole head): no
  failure; 84 with 100% in the slab, the lowest at 96.3% (false teeth in the ear region of a whole-head scan, left
  out).
- These two sweeps were run with the flat view (`--pitch 0`), before the tipped view became the default and before
  the rule on small pieces off the focal surface. The current code was then run on 69 of those scans (48
  ToothFairy3, 21 clinical), chosen to include the difficult ones, in three views. No failure; the default and the
  `--no-tilt` images are as wide as the flat one on every scan (within 0.5 mm) with the thickest part of the slab
  within 6 mm; 57 of the 69 have 100% in the slab with the default, the lowest again at 96.3%.
- Synthetic variants of full scans: upper jaw only, lower jaw only, no teeth, upper jaw only without teeth, one
  side only, front teeth only, a handful of molars, canals only.
- A synthetic phantom with known geometry (`pytest tests`): true tooth heights and arch lengths, left and right,
  pixel-to-scan mapping, levelling of a tilted head, CPU and GPU giving the same image.

Time per scan on a GPU: about 1 s for the panoramic once the scan is in memory and segmented (2–4 s for
0.15 mm scans); the segmentation itself takes 4–8 s.

## Black borders

Black at the edge of a panoramic is where the scan ends, not a gap in the reconstruction: pixels whose ray lies
mostly outside the acquired volume are painted black. When the head is pitched in the scanner, levelling the bite
turns the flat top and bottom of the scan into curves, so the black edge is curved too (higher in front, lower at
the back, or the opposite). `--no-tilt` keeps the edges straight and the bite line as the head was positioned.

## Limits

- The scan must contain something of a jaw that the network can segment (teeth, canals or jawbone). An empty
  segmentation is an error, not a guess.
- One curve serves both jaws: with a large overjet or a wide open mouth the two arches are a few millimetres off
  it, which changes their horizontal scale by a few percent in opposite directions. `--jaw` removes this.
- Without teeth the head is not levelled (there is no occlusal plane to measure): the image follows the position
  of the head in the scanner, tipped 8° from it. With the teeth of one side only, it is levelled from back to front
  but not rolled.
- The geometry is only as good as the segmentation. In scans of the whole head the network sometimes labels bone
  of the ear region as teeth. Small groups are recognised and ignored; a false group as large as a tooth is not,
  and the panoramic then runs on a few centimetres behind the jaw on that side (the dentition itself is unaffected).
- Left and right come from the file header (`--orientation header`). A file with a wrong header gives a mirrored
  or upside-down result, as it does for the segmentation itself.

## In this repository

| | |
|---|---|
| `cbctpano/` | the package: `cli.py` (the command), `api.py` (`panoramic`), `pipeline.py` and `geometry.py` (head frame, arch, focal surface, slab), `tone.py` (styles), `segment.py` (loads the segmentation network when it is installed), `labels.py` (ToothFairy3 ids) |
| `tests/` | the synthetic phantom and its tests (`pytest tests`) |
| `docs/` | the images of this page; `make_figures.py` renders the still ones again |
| `docs/tutorial/` | the interactive 3D page the animations were recorded from (see below) |

To open the 3D page yourself (drag to turn the head, step through at your own pace), export the two scans it shows
and serve the folder:

```bash
pip install scikit-image
export TOOTHFAIRY3=/path/to/ToothFairy3      # with imagesTr/ and the segmentations in pred/
python docs/tutorial/export_case.py ToothFairy3F_023 regular "A regular scan" "Full dentition, mouth closed."
python docs/tutorial/export_case.py ToothFairy3F_001 open "Mouth open, teeth missing" "Jaws apart and shifted."
python -m http.server -d docs/tutorial 8000  # then open http://localhost:8000
```

The images and animations of this page are made from scans of the
[ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/) training set, segmented with the network above. ToothFairy3
is released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); the files in `docs/` that
show its scans carry the same licence.
