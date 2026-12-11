import numpy as np
import pytest
import SimpleITK as sitk
import torch

from cbctpano import panoramic

from . import phantom


@pytest.fixture(scope="module")
def full():
    return phantom.build()


def centroid(labels, ids):
    rows, cols = np.nonzero(np.isin(labels, ids))
    return rows.mean(), cols.mean()


def test_every_structure_is_inside_the_slab(full):
    pano = panoramic(*full, device="cpu", orientation="raw")
    assert pano.info["coverage"] == 1.0
    assert pano.info["fold_use"] < 1.0
    seen = set(np.unique(pano.labels))
    expected = {i for q in (10, 20, 30, 40) for i in range(q + 1, q + 8)}
    assert expected <= seen, "a tooth is missing from the panoramic"
    assert {100 + i for i in expected} <= seen, "a pulp is missing from the panoramic"
    assert {3, 4} <= seen, "an alveolar canal is missing from the panoramic"


def test_layout_right_is_left_and_up_is_up(full):
    pano = panoramic(*full, device="cpu", orientation="raw")
    w = pano.labels.shape[1]
    assert centroid(pano.labels, [17, 47])[1] < w / 2 < centroid(pano.labels, [27, 37])[1]  # patient's right on the left
    assert centroid(pano.labels, [4])[1] < centroid(pano.labels, [3])[1]
    assert centroid(pano.labels, [11, 21])[0] < centroid(pano.labels, [31, 41])[0]  # upper teeth above lower teeth
    cols = [centroid(pano.labels, [i])[1] for i in (17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27)]
    assert cols == sorted(cols), "teeth are not in anatomical order along the image"


def test_millimetres_are_true(full):
    # in the levelled view: tipping the head (the default) makes teeth lean in the image, as in a radiograph
    pano = panoramic(*full, device="cpu", orientation="raw", pixel=0.25, pitch=0.0)
    # height of a tooth: rows are true heights
    rows = np.nonzero((pano.labels == 13).any(1))[0]
    height = (rows[-1] - rows[0] + 1) * pano.pixel
    assert abs(height - (phantom.UPPER_Z[1] - phantom.UPPER_Z[0])) < 1.0
    # distance between the two canines along the arch: columns are arc length on the arch curve
    th = phantom.tooth_angles()[2]
    true = phantom.arc_between(-th, th)
    measured = (centroid(pano.labels, [23])[1] - centroid(pano.labels, [13])[1]) * pano.pixel
    assert abs(measured - true) / true < 0.05
    # teeth are not stretched or squeezed sideways either
    cols = np.nonzero((pano.labels == 15).any(0) | (pano.labels == 115).any(0))[0]
    assert abs((cols[-1] - cols[0] + 1) * pano.pixel - 2 * phantom.TOOTH_R) < 1.5


def test_pixels_map_back_into_the_scan(full):
    image, labels = full
    pano = panoramic(image, labels, device="cpu", orientation="raw")
    arr = sitk.GetArrayFromImage(labels)
    for tooth in (16, 21, 34, 47):
        r, c = centroid(pano.labels, [100 + tooth])
        x, y, z = pano.to_scan([c], [r])[0] / phantom.SPACING
        assert arr[int(round(z)), int(round(y)), int(round(x))] in (tooth, 100 + tooth)


def test_styles_and_outputs(full):
    pano = panoramic(*full, device="cpu", orientation="raw", styles=("xray", "mean", "mip", "slice"), bits=16)
    shapes = {v.shape for v in pano.images.values()}
    assert len(shapes) == 1 and pano.labels.shape in shapes
    assert all(v.dtype == np.uint16 and v.max() > 30000 for v in pano.images.values())
    assert pano.overlay().shape == (*pano.labels.shape, 3)
    r, c = centroid(pano.labels, [116])
    r, c = int(r), int(c)
    # the thin section goes through the pulp: there it is darker than the dentine beside it
    assert pano.images["slice"][r, c] < pano.images["slice"][r, c + int(2 / pano.pixel)]
    assert isinstance(pano.geometry_dict()["arch_xy"], list)


@pytest.mark.parametrize("kwargs", [dict(upper=False), dict(lower=False), dict(teeth=False),
                                    dict(lower=False, teeth=False), dict(upper=False, teeth=False),
                                    dict(missing=tuple(range(11, 28)) + tuple(range(41, 45)))])
def test_missing_parts_still_give_a_panoramic(kwargs):
    image, labels = phantom.build(**kwargs)
    pano = panoramic(image, labels, device="cpu", orientation="raw")
    h, w = pano.labels.shape
    assert h > 40 and w * pano.pixel > 80, "the panoramic does not span the arch"
    assert pano.info.get("coverage", 1.0) == 1.0
    assert pano.info["min_radius"] >= 8.0


@pytest.mark.parametrize("jaw", ["upper", "lower"])
def test_single_jaw(full, jaw):
    pano = panoramic(*full, device="cpu", orientation="raw", jaw=jaw)
    mine, other = ((11, 27), (31, 47)) if jaw == "upper" else ((31, 47), (11, 27))
    assert pano.info["coverage"] == 1.0
    assert np.isin(pano.labels, range(mine[0], mine[1] + 1)).sum() > 10 * np.isin(
        pano.labels, range(other[0], other[1] + 1)).sum()


def test_tilted_head_is_levelled():
    image, labels = phantom.build(tilt_deg=12.0)
    pano = panoramic(image, labels, device="cpu", orientation="raw", pitch=0.0)
    assert abs(pano.info["tilt_deg"] - 12.0) < 3.0
    rows = [centroid(pano.labels, [i])[0] for i in (16, 13, 11, 21, 23, 26)]
    assert max(rows) - min(rows) < 2.0 / pano.pixel, "the upper teeth are not on one level"
    flat = panoramic(image, labels, device="cpu", orientation="raw", tilt=False)
    rows = [centroid(flat.labels, [i])[0] for i in (16, 13, 11, 21, 23, 26)]
    assert max(rows) - min(rows) > 3.0 / flat.pixel


def test_pitch_tips_the_bite_line(full):
    flat = panoramic(*full, device="cpu", orientation="raw", pitch=0.0)
    smile = panoramic(*full, device="cpu", orientation="raw")  # the default: 8 degrees
    assert smile.info["pitch_deg"] == 8.0

    def rise(p):  # how much higher the first molars sit than the central incisors, in mm
        return (centroid(p.labels, [11, 21])[0] - centroid(p.labels, [16, 26])[0]) * p.pixel

    assert abs(rise(flat)) < 1.0
    assert 2.0 < rise(smile) < 8.0, "chin-down pitch must lift the back teeth: a smile, not a frown"
    assert smile.info["coverage"] == 1.0
    # tipping is a change of view only: the same arch, ending in the same places
    assert abs(smile.info["arch_length"] - flat.info["arch_length"]) < 0.02 * flat.info["arch_length"]


def test_header_orientation(full):
    """The same head stored with flipped axes and an honest header gives the same panoramic."""
    image, labels = full
    ref = panoramic(image, labels, device="cpu", orientation="raw")
    lps = [sitk.DICOMOrient(sitk.Image(im), "LPS") for im in (_as_rpi(image), _as_rpi(labels))]
    pano = panoramic(*lps, device="cpu")
    assert pano.images["xray"].shape == ref.images["xray"].shape
    assert np.abs(pano.images["xray"].astype(int) - ref.images["xray"].astype(int)).mean() < 1.0


def _as_rpi(im):
    im = sitk.Image(im)
    im.SetDirection((-1, 0, 0, 0, 1, 0, 0, 0, -1))  # array axes towards Right, Posterior, Inferior, in LPS terms
    return im


def test_a_stray_speck_does_not_thicken_the_slab(full):
    image, labels = full
    clean = panoramic(image, labels, device="cpu", orientation="raw")
    arr = sitk.GetArrayFromImage(labels)
    c = phantom.arch(0.0) / phantom.SPACING  # front of the arch: put a few "canine" voxels 22 mm behind it
    arr[60:62, int(c[1] + 22 / phantom.SPACING), int(c[0]):int(c[0]) + 3] = 13
    dirty = sitk.GetImageFromArray(arr)
    dirty.CopyInformation(labels)
    pano = panoramic(image, dirty, device="cpu", orientation="raw")
    assert pano.info["half_thickness_max"] < clean.info["half_thickness_max"] + 0.5
    assert 0 < pano.info["stray_mm3"] < 2 and pano.info["coverage"] < 1.0
    assert pano.images["xray"].shape == clean.images["xray"].shape


def test_false_teeth_far_behind_the_jaws_do_not_stretch_the_panoramic(full):
    image, labels = full
    clean = panoramic(image, labels, device="cpu", orientation="raw")
    arr = sitk.GetArrayFromImage(labels)
    y = int(100 / phantom.SPACING)  # 40 mm behind the ends of the arch, as the ear region of a whole-head scan
    for x_mm, lab in ((phantom.X0 - 30, 18), (phantom.X0 + 30, 4)):
        x = int(x_mm / phantom.SPACING)
        arr[60:66, y:y + 6, x:x + 6] = lab  # 27 mm^3 each: a "wisdom tooth" and a piece of "canal"
    dirty = sitk.GetImageFromArray(arr)
    dirty.CopyInformation(labels)
    pano = panoramic(image, dirty, device="cpu", orientation="raw")
    assert abs(pano.info["arch_length"] - clean.info["arch_length"]) < 2.0
    assert pano.info["half_thickness_max"] < clean.info["half_thickness_max"] + 0.5
    assert 50 < pano.info["stray_mm3"] < 58 and pano.info["coverage"] < 1.0


def test_two_short_pieces_of_canal_are_both_kept(full):
    image, labels = full
    arr = sitk.GetArrayFromImage(labels)
    arr[~np.isin(arr, (3, 4))] = 0
    arr[:, :int(52 / phantom.SPACING)] = 0  # only the last centimetre of each canal, 45 mm apart
    assert 20 < (arr == 3).sum() * phantom.SPACING ** 3 < 150
    stubs = sitk.GetImageFromArray(arr)
    stubs.CopyInformation(labels)
    pano = panoramic(image, stubs, device="cpu", orientation="raw")
    assert pano.info["coverage"] == 1.0 and pano.info["stray_mm3"] < 2
    assert {3, 4} <= set(np.unique(pano.labels))


def test_empty_segmentation_is_refused(full):
    image, labels = full
    with pytest.raises(ValueError):
        panoramic(image, labels * 0, device="cpu", orientation="raw")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_matches_cpu(full):
    cpu = panoramic(*full, device="cpu", orientation="raw", styles=("xray", "mip"))
    gpu = panoramic(*full, device="cuda", orientation="raw", styles=("xray", "mip"))
    for k in cpu.images:
        assert cpu.images[k].shape == gpu.images[k].shape
        assert np.abs(cpu.images[k].astype(int) - gpu.images[k].astype(int)).mean() < 0.5
