"""A synthetic jaw: two elliptical arches of cylindrical teeth with pulps, jawbones and alveolar canals.
Everything about it is known exactly, so the geometry of the panoramic can be checked in millimetres."""
import numpy as np
import SimpleITK as sitk
from scipy.spatial import cKDTree

SPACING = 0.5
SHAPE = (170, 210, 220)  # z, y, x
A, B, X0, Y0 = 24.0, 40.0, 55.0, 12.0
UPPER_Z, LOWER_Z = (22.0, 40.0), (42.0, 60.0)
TOOTH_R, PULP_R = 3.0, 0.8


def arch(theta):
    return np.stack([X0 + A * np.sin(theta), Y0 + B * (1 - np.cos(theta))], -1)


def tooth_angles():
    """Angle of each tooth; positive angles are on the patient's right (+x)."""
    k = np.arange(1, 8)
    return np.radians(11.0 * k - 5.0)


def fdi(jaw, right, k):
    return {("upper", True): 10, ("upper", False): 20, ("lower", False): 30, ("lower", True): 40}[(jaw, right)] + k


def build(upper=True, lower=True, teeth=True, tilt_deg=0.0, missing=()):
    """Returns (image, labels) as SimpleITK images in the canonical layout (z down, y back, x to the right)."""
    Z, Y, X = SHAPE
    z, y, x = (np.arange(n) * SPACING for n in SHAPE)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    dense = np.linspace(np.radians(-100), np.radians(100), 2000)
    dist, idx = cKDTree(arch(dense)).query(np.stack([xx, yy], -1).reshape(-1, 2))
    dist, side = dist.reshape(Y, X), np.sign(dense[idx]).reshape(Y, X)
    lab = np.zeros(SHAPE, np.uint8)
    zz = z[:, None, None]
    if upper:
        lab[((zz >= 8) & (zz < 34)) & (dist < 6)[None]] = 2
    if lower:
        lab[((zz >= 48) & (zz < 76)) & (dist < 6)[None]] = 1
        canal = ((zz - 67) ** 2 + dist[None] ** 2 < 1.2 ** 2) & (np.abs(dense[idx]).reshape(Y, X) > np.radians(35))[None]
        lab[canal & (side > 0)[None]] = 4
        lab[canal & (side < 0)[None]] = 3
    if teeth:
        for jaw, (z0, z1), on in (("upper", UPPER_Z, upper), ("lower", LOWER_Z, lower)):
            if not on:
                continue
            for k, th in enumerate(tooth_angles(), 1):
                for right in (True, False):
                    i = fdi(jaw, right, k)
                    if i in missing:
                        continue
                    c = arch(th if right else -th)
                    r2 = (xx - c[0]) ** 2 + (yy - c[1]) ** 2
                    inz = (zz >= z0) & (zz < z1)
                    lab[inz & (r2 < TOOTH_R ** 2)[None]] = i
                    lab[((zz >= z0 + 2) & (zz < z1 - 2)) & (r2 < PULP_R ** 2)[None]] = 100 + i
    value = np.zeros(256, np.float32)
    value[[1, 2]] = 1000
    value[11:49] = 2000
    value[111:149] = 500
    value[[3, 4]] = 300
    img = value[lab] - 1000.0
    image, labels = sitk.GetImageFromArray(img), sitk.GetImageFromArray(lab)
    for im in (image, labels):
        im.SetSpacing((SPACING,) * 3)
    if tilt_deg:
        # pitch the head about the x axis through the volume centre
        t = sitk.Euler3DTransform()
        t.SetCenter([n * SPACING / 2 for n in SHAPE[::-1]])
        t.SetRotation(np.radians(tilt_deg), 0, 0)
        image = sitk.Resample(image, image, t, sitk.sitkLinear, -1000.0)
        labels = sitk.Resample(labels, labels, t, sitk.sitkNearestNeighbor, 0)
    return image, labels


def arc_between(theta0, theta1, n=4000):
    p = arch(np.linspace(theta0, theta1, n))
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
