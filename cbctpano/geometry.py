"""Panoramic geometry from a segmentation.

Everything is expressed in a curvilinear coordinate system built around one smooth arch curve:

    s  arc length along the arch, from the patient's right end to the left end   (image columns)
    z  height along the head's vertical axis, increasing downwards               (image rows)
    d  signed distance from the arch along its horizontal normal, + = outwards   (depth of the ray)

A pixel (s, z) is a horizontal ray along d. The slab that is sampled on that ray is [D - W, D + W], where the
focal surface D(s, z) and the half thickness W(s, z) are smooth fields fitted to the segmentation: D follows the
pulps, teeth and canals, W is as large as needed for every voxel of those structures to fall inside the slab.
Rows are parallel planes and columns are vertical planes, whatever the jaws do, so the image cannot fold or tear.
"""
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, label

from . import labels as L


def rotate(p, M):
    """p @ M for (..., 3) points and a 3x3 matrix, written out per component: batched matmul on millions of
    3-vectors is the one operation that returned wrong numbers on a ROCm build, and this is just as fast."""
    M = torch.as_tensor(np.asarray(M), dtype=p.dtype, device=p.device)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return torch.stack([x * M[0, i] + y * M[1, i] + z * M[2, i] for i in range(3)], -1)


# --------------------------------------------------------------------------------------------- structure points

@dataclass
class Points:
    """Voxels of the segmented structures as a point cloud. xyz in mm."""
    xyz: torch.Tensor     # (N, 3) float32
    label: torch.Tensor   # (N,) int64, ToothFairy3 id
    group: torch.Tensor   # (N,) int64, labels.* group
    weight: torch.Tensor  # (N,) float32, mm^3 each point stands for

    def of(self, *groups):
        return torch.isin(self.group, torch.tensor(groups, device=self.group.device))

    def where(self, mask):
        return Points(self.xyz[mask], self.label[mask], self.group[mask], self.weight[mask])


def extract_points(seg, spacing, device, pitch=0.35):
    """seg: (Z, Y, X) uint8 array, spacing (z, y, x) mm.

    Critical structures are taken at up to `pitch` mm between points, i.e. every voxel of an ordinary scan: the
    coverage guarantee is checked on these points, and the slab's margin is larger than what a finer scan leaves
    between them. Bones, sinuses and pharynx only steer the geometry and are taken twice as coarse."""
    critical = np.zeros(16, bool)
    critical[list(L.CRITICAL)] = True
    sz, sy, sx = spacing
    fine = max(1, int(pitch / min(spacing)))
    out = []
    for step, wanted in ((fine, critical), (2 * fine, ~critical)):
        sub = seg[::step, ::step, ::step]
        group = L.GROUP_OF[sub]
        zyx = np.argwhere(wanted[group] & (group > 0))
        out.append((zyx.astype(np.float32) * step + (step - 1) / 2, sub[tuple(zyx.T)], sz * sy * sx * step ** 3))
    xyz = np.concatenate([o[0][:, ::-1] * np.array([sx, sy, sz], np.float32) for o in out])
    label = np.concatenate([o[1] for o in out]).astype(np.int64)
    weight = np.concatenate([np.full(len(o[0]), o[2], np.float32) for o in out])
    return Points(torch.from_numpy(np.ascontiguousarray(xyz)).to(device), torch.from_numpy(label).to(device),
                  torch.from_numpy(L.GROUP_OF[label].astype(np.int64)).to(device), torch.from_numpy(weight).to(device))


# ------------------------------------------------------------------------------------------------- head frame

def _crown(tooth, metal, upper, cell=0.5, reach=8.0):
    """Metal that caps a tooth: the points stacked on its occlusal end, and the area (mm^2) over which metal lies
    directly against that end. A crown sits on its stump over tens of mm^2; the restoration of the other jaw,
    biting on a natural tooth, touches it at a few cusps at most."""
    out = 1.0 if upper else -1.0  # upper teeth end downwards (+z), lower teeth upwards
    lo = tooth[:, :2].min(0).values
    size = ((tooth[:, :2].max(0).values - lo) / cell).long() + 1

    def column(q):
        ij = ((q[:, :2] - lo) / cell).long()
        return ij[:, 0] * size[1] + ij[:, 1], ((ij >= 0) & (ij < size)).all(1)

    end = torch.full((int(size[0] * size[1]),), -1e9, device=tooth.device)
    end = end.scatter_reduce_(0, column(tooth)[0], tooth[:, 2] * out, "amax")  # where each column of the tooth ends
    col, inside = column(metal)
    beyond = metal[:, 2] * out - end[col.clamp(0, len(end) - 1)]
    touching = torch.unique(col[inside & (beyond > 0) & (beyond < 1.0)])
    cap = inside & (beyond > 0) & (beyond < reach) & torch.isin(col, touching)
    return metal[cap], float(len(touching)) * cell ** 2


def occlusal_tilt(points, max_deg=25.0, ridge=300.0, min_mm3=30.0, crown_mm2=6.0, log=None):
    """Tilt of the occlusal plane, from the biting ends of the teeth (wisdom teeth excluded).

    Each tooth contributes the centre of its occlusal fifth: unlike the centroid of the whole tooth it does not
    depend on how long the root is. A tooth under a crown ends where its crown ends, but which metal is its crown
    is less certain than where a natural tooth ends, so capped teeth count for a quarter. One plane direction is
    fitted to both jaws together (each jaw keeps its own height), with a ridge prior towards 'no tilt': a full
    arch decides its own plane, a few teeth in a row barely move it. The roll is only as free as the teeth are
    shared between the two sides: across one side alone, the heights of the teeth follow the tooth type and the
    curve of the arch, not the roll of the head. Returns the (a, b) of z = a x + b y and the
    number of teeth used."""
    rows, weights, sides = [], [], []
    metal = points.xyz[points.group == L.METAL]
    for ids, upper in (([*range(11, 18), *range(21, 28)], True), ([*range(31, 38), *range(41, 48)], False)):
        tips, wts, right = [], [], []
        for i in ids:
            m = points.label == i
            if float(points.weight[m].sum()) < min_mm3:
                continue
            p = points.xyz[m]
            capped = False
            if len(metal):
                crown, area = _crown(p, metal, upper)
                capped = area >= crown_mm2
                if capped:
                    p = torch.cat([p, crown])
            cut = torch.quantile(p[:: max(1, len(p) // 100_000), 2], 0.8 if upper else 0.2)
            tips.append(p[p[:, 2] >= cut if upper else p[:, 2] <= cut].mean(0).cpu().numpy())
            wts.append(0.25 if capped else 1.0)
            right.append(L.SIDE_OF[i] > 0)
            if log is not None:  # for figures: where each tooth was found to end
                log.setdefault("tips", []).append(dict(tooth=i, xyz=tips[-1].tolist(), capped=bool(capped)))
        if len(tips) >= 3:
            c, w = np.array(tips, np.float64), np.array(wts)
            rows.append(c - (c * w[:, None]).sum(0) / w.sum())
            weights.append(w)
            sides.append(np.array(right))
    if not rows:
        return np.zeros(2), 0
    c, base, right = np.concatenate(rows), np.concatenate(weights), np.concatenate(sides)
    shared = min(base[right].sum(), base[~right].sum()) / max(base[right].sum(), base[~right].sum())
    prior = ridge * np.diag([1 / max(shared, 1e-3), 1.0])  # on the slope across the head (roll), along it (pitch)
    w = base.copy()
    ab = np.zeros(2)
    for _ in range(10):  # Huber reweighting: an impacted or ectopic tooth must not tilt the plane
        A = c[:, :2] * w[:, None]
        ab = np.linalg.solve(A.T @ c[:, :2] + prior, A.T @ c[:, 2])
        res = np.abs(c[:, 2] - c[:, :2] @ ab)
        w = base * np.minimum(1.0, 2.0 / np.maximum(res, 1e-6))
    t = np.linalg.norm(ab)
    lim = np.tan(np.radians(max_deg))
    if t > lim:
        ab *= lim / t
    return ab, len(c)


def frame_from_tilt(ab):
    """Rotation (rows = frame axes in scan coordinates) that makes the plane z = a x + b y horizontal while
    keeping the x axis as close as possible to the scan's."""
    n = np.array([-ab[0], -ab[1], 1.0])
    n /= np.linalg.norm(n)
    ex = np.array([1.0, 0.0, 0.0])
    ex -= ex @ n * n
    ex /= np.linalg.norm(ex)
    return np.stack([ex, np.cross(n, ex), n])


# -------------------------------------------------------------------------------------------------- arch curve

def _smooth_open(p, sigma):
    """Gaussian smoothing of an open polyline (rows of p) that keeps its ends in place (odd reflection)."""
    if sigma <= 0 or len(p) < 3:
        return p
    n = min(len(p) - 1, int(4 * sigma) + 1)
    head = 2 * p[:1] - p[n:0:-1]
    tail = 2 * p[-1:] - p[-2:-n - 2:-1]
    return gaussian_filter1d(np.concatenate([head, p, tail]), sigma, axis=0, mode="nearest")[n:-n]


def _resample(p, step):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    t = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(round(t[-1] / step)), 2)
    ti = np.linspace(0, t[-1], n + 1)
    return np.stack([np.interp(ti, t, p[:, 0]), np.interp(ti, t, p[:, 1])], 1)


def _extend(p, length, step):
    """Prolong a polyline straight along its end tangents."""
    k = min(len(p) - 1, max(2, int(round(4 / step))))
    t0 = p[0] - p[k]
    t1 = p[-1] - p[-1 - k]
    t0 /= np.linalg.norm(t0)
    t1 /= np.linalg.norm(t1)
    n = int(round(length / step))
    i = np.arange(n, 0, -1)[:, None] * step
    j = np.arange(1, n + 1)[:, None] * step
    return np.concatenate([p[0] + i * t0, p, p[-1] + j * t1])


class Arch:
    """Smooth open curve in the horizontal plane, sampled every `step` mm. Normals point outwards (buccal)."""

    def __init__(self, xy, step):
        self.xy = np.asarray(xy, np.float64)
        self.step = step
        t = np.gradient(self.xy, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        self.tangent = t
        self.normal = np.stack([-t[:, 1], t[:, 0]], 1)
        dt = np.gradient(t, axis=0) / step
        self.curvature = -(dt * self.normal).sum(1)  # > 0 where the centre of curvature is on the inner side

    @property
    def length(self):
        return (len(self.xy) - 1) * self.step

    def at(self, s):
        """Position and normal at arc lengths s (array)."""
        i = np.clip(s / self.step, 0, len(self.xy) - 1)
        i0 = np.minimum(i.astype(int), len(self.xy) - 2)
        f = (i - i0)[:, None]
        xy = self.xy[i0] * (1 - f) + self.xy[i0 + 1] * f
        n = self.normal[i0] * (1 - f) + self.normal[i0 + 1] * f
        return xy, n / np.linalg.norm(n, axis=1, keepdims=True)

    def project(self, xy, chunk=200_000):
        """Nearest point of the curve for each row of the tensor xy (N, 2): arc length s and signed distance d."""
        dev = xy.device
        c = torch.as_tensor(self.xy, dtype=torch.float32, device=dev)
        t = torch.as_tensor(self.tangent, dtype=torch.float32, device=dev)
        n = torch.as_tensor(self.normal, dtype=torch.float32, device=dev)
        s = torch.empty(len(xy), device=dev)
        d = torch.empty(len(xy), device=dev)
        for a in range(0, len(xy), chunk):
            p = xy[a:a + chunk]
            j = torch.cdist(p, c).argmin(1)
            r = p - c[j]
            s[a:a + chunk] = j * self.step + (r * t[j]).sum(1)
            d[a:a + chunk] = (r * n[j]).sum(1)
        return s, d


def _circle_fit(xy, w):
    A = np.column_stack([xy, np.ones(len(xy))]) * w[:, None]
    b = -(xy ** 2).sum(1) * w
    (a1, a2, a3), *_ = np.linalg.lstsq(A, b, rcond=None)
    c = np.array([-a1 / 2, -a2 / 2])
    return c, np.sqrt(max(c @ c - a3, 0.0))


def _trimmed_mean(H, values, trim=0.05):
    """Weighted mean of `values` along the rows of the histogram H, ignoring the outer `trim` of the weight on
    each side. Unlike a median it moves smoothly between two bands (the two dental arches seen from above)."""
    cum = np.cumsum(H, 1)
    tot = np.maximum(cum[:, -1:], 1e-12)
    inner = np.clip(np.minimum(cum, (1 - trim) * tot) - np.maximum(cum - H, trim * tot), 0, None)
    return (inner * values).sum(1) / np.maximum(inner.sum(1), 1e-12)


def _polar_arch(xy, w, centre):
    """Mean radius per degree around `centre`, opened at the largest empty sector, walked clockwise so that
    the centre stays on the inner side. Returns a polyline, or None when there is nothing to follow."""
    rel = xy - centre
    theta = np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360
    r = np.linalg.norm(rel, axis=1)
    rmax = int(r.max()) + 2
    H, _, _ = np.histogram2d(theta, r, bins=[360, rmax], range=[[0, 360], [0, rmax]], weights=w)
    H = gaussian_filter1d(H, 1.0, axis=0, mode="wrap")
    tot = H.sum(1)
    if not (tot > 0).any():
        return None
    filled = tot > 0.03 * np.median(tot[tot > 0])
    if filled.sum() < 5:
        return None
    # The arch is open at the back (+y): force an opening there if the evidence closes the ring, then open the
    # curve at the widest empty sector, counting the one that faces backwards three times.
    back = (np.arange(360) - 90 + 180) % 360 - 180  # signed angle from the +y direction
    if (~filled).sum() < 20:
        filled = filled & (np.abs(back) > 45)
    idx = np.flatnonzero(filled)
    gaps = np.diff(np.concatenate([idx, [idx[0] + 360]]))
    faces_back = np.array([(np.abs(back[(i + np.arange(1, n)) % 360]) < 20).any() if n > 1 else False
                           for i, n in zip(idx, gaps)])
    g = (gaps * np.where(faces_back, 3, 1)).argmax()
    start = idx[(g + 1) % len(idx)]  # first filled degree after the gap, going counter-clockwise
    order = (start + np.arange(360 - gaps[g] + 1)) % 360
    rad = _trimmed_mean(H[order], np.arange(rmax) + 0.5)
    ok = filled[order]
    rad = np.interp(np.arange(len(order)), np.flatnonzero(ok), rad[ok])
    ang = np.radians(order + 0.5)
    poly = centre + rad[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
    return poly[::-1]  # clockwise


def _straighten_ends(xy, step, trim, min_radius=10.0):
    """Cut each end back to where the curve stops bending sharply (seen end-on, the back of a ramus or of the last
    molar hooks the fitted curve around) and prolong it straight to its original length."""
    arch = Arch(xy, step)
    n = len(xy)
    k = int(round(trim / step))
    sharp = np.abs(arch.curvature) > 1 / min_radius
    third = n // 3
    a = (np.flatnonzero(sharp[:third])[-1] + 1 + k) if sharp[:third].any() else 0
    b = (n - third + np.flatnonzero(sharp[n - third:])[0] - k) if sharp[n - third:].any() else n
    a, b = min(a, third), max(b, n - third)
    if a == 0 and b == n:
        return xy
    core = xy[a:b]
    m = min(len(core) - 1, max(2, int(round(8 / step))))
    t0 = core[0] - core[m]
    t1 = core[-1] - core[-1 - m]
    t0 /= np.linalg.norm(t0)
    t1 /= np.linalg.norm(t1)
    head = core[0] + np.arange(a, 0, -1)[:, None] * step * t0
    tail = core[-1] + np.arange(1, n - b + 1)[:, None] * step * t1
    return np.concatenate([head, core, tail])


def fit_arch(xy, w, side, step=0.5, smooth=6.0, log=None):
    """Arch curve through horizontal evidence points.

    xy (N, 2) mm, w (N,) weights, side (N,) +1 patient's right / -1 left / 0 unknown (x grows towards the right).
    The curve runs from the patient's right end to the left end, i.e. normals (-ty, tx) point outwards.

    The curve is traced around a centre. A circle fitted to the evidence gives the centre of a whole arch, but
    through one side of a jaw alone it can put it on the jaw itself or on the cheek side. So the plausible centres
    are all tried (the circle's, its mirror image across the evidence, a point 40 mm to the tongue side) and the
    curve that passes through the most evidence, with the cheeks on its outer side, is kept."""
    log = log if log is not None else {}
    m = (xy * w[:, None]).sum(0) / w.sum()
    centre, radius = _circle_fit(xy, w)
    _, evecs = np.linalg.eigh(np.cov((xy - m).T, aweights=w))
    u = evecs[:, 0]  # direction across the evidence
    lingual = -np.sign((side * w).sum())  # right side of the mouth -> the tongue is towards -x
    beside = m + 40.0 * (u * (np.sign(u[0] * lingual) or 1.0) if lingual else u * (np.sign(u[1]) or 1.0))
    centres = [("fallback", beside)] if not 12.0 <= radius <= 70.0 else \
        [("circle", centre), ("mirrored", centre - 2 * ((centre - m) @ u) * u), ("beside", beside)]
    xy_t = torch.as_tensor(xy, dtype=torch.float32)

    def trace(centre):
        poly = _polar_arch(xy, w, centre)
        if poly is None or len(poly) < 4:
            return None, -np.inf
        arch = Arch(_straighten_ends(_smooth_open(_resample(poly, step), smooth / step), step, trim=4.0), step)
        arch = refine_arch(arch, xy, w, smooth=smooth)
        s, d = (v.numpy() for v in arch.project(xy_t))
        j = np.clip(np.round(s / step).astype(int), 0, len(arch.xy) - 1)
        on = (np.abs(d) < 10.0) & (s >= 0) & (s <= arch.length)
        score = w[on].sum() / w.sum()  # share of the evidence the curve passes through
        if side.any() and (side * w * arch.normal[j, 0]).sum() < 0:
            score -= 1.0  # the patient's right would be on the inner side
        if np.abs(arch.curvature).max() > 1 / 8.0:
            score -= 0.5  # a kink
        return arch, float(score)

    best, best_score = None, -np.inf
    for name, c in centres:
        arch, score = trace(c)
        if arch is not None and score > best_score + (0.02 if best is not None else 0.0):  # ties go to the first
            best, best_score, log["centre"] = arch, score, name
    if best is None:
        raise ValueError("no arch evidence in the segmentation")
    log["circle_radius"] = float(radius)
    return best


def refine_arch(arch, xy, w, extra=None, smooth=6.0, min_radius=8.0, iterations=3, log=None):
    """Slide the curve along its normals onto the mean of the evidence across it. The shift is smooth and damped,
    so the curve can only relax towards the middle of the arch, never kink.

    extra = (xy, w): fallback evidence, used only along the stretches where the main evidence is missing."""
    step = arch.step
    xy_t = torch.as_tensor(xy, dtype=torch.float32)
    bin_mm, reach = 2.0, 15.0
    values = np.arange(int(2 * reach)) + 0.5 - reach

    def across(ext, xy_t, w, nb):
        s, d = (v.numpy() for v in ext.project(xy_t))
        keep = np.abs(d) < reach
        return np.histogram2d(s[keep], d[keep], bins=[nb, int(2 * reach)],
                              range=[[0, nb * bin_mm], [-reach, reach]], weights=w[keep])[0]

    for _ in range(iterations):
        ext = Arch(_extend(arch.xy, 30.0, step), step)
        nb = int(np.ceil(ext.length / bin_mm))
        H = across(ext, xy_t, w, nb)
        tot = H.sum(1)
        level = np.median(tot[tot > 0])
        first, last = np.flatnonzero(tot > 0.03 * level)[[0, -1]]  # the main evidence alone decides the extent
        if extra is not None:
            He = across(ext, torch.as_tensor(extra[0], dtype=torch.float32), extra[1], nb)
            missing = np.clip(1 - gaussian_filter1d(tot, 2.0, mode="nearest") / (0.3 * level), 0, 1)
            missing[:first], missing[last + 1:] = 0, 0
            H = H + He * missing[:, None]
            tot = H.sum(1)
        ok = tot > 0.03 * level
        mean = _trimmed_mean(H, values)
        centres = (np.arange(nb) + 0.5) * bin_mm
        shift = np.interp(np.arange(len(ext.xy)) * step, centres[ok], mean[ok])
        shift = 0.7 * gaussian_filter1d(shift, smooth / step, mode="nearest")
        a, b = int(first * bin_mm / step), int(np.ceil((last + 1) * bin_mm / step)) + 1
        arch = Arch(_straighten_ends(_smooth_open(_resample((ext.xy + shift[:, None] * ext.normal)[a:b], step),
                                                  smooth / step), step, trim=4.0), step)

    # Guarantee: bound the curvature, so that rays of neighbouring columns cannot cross inside the slab.
    sigma = smooth
    while np.abs(arch.curvature).max() > 1 / min_radius and sigma < 40:
        sigma *= 1.4
        arch = Arch(_straighten_ends(_smooth_open(arch.xy, sigma / step), step, trim=4.0), step)
    if log is not None:
        log["arch_smoothing"] = sigma
        log["arch_length"] = arch.length
        log["min_radius"] = float(1 / max(np.abs(arch.curvature).max(), 1e-6))
    return arch


# ---------------------------------------------------------------------------------------------- focal trough

def _blur(x, sigma):
    """Separable Gaussian blur of a (H, W) tensor, replicate padding."""
    r = max(int(3 * sigma), 1)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k /= k.sum()
    x = x[None, None]
    x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (r, r, 0, 0), mode="replicate"), k[None, None, None])
    x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (0, 0, r, r), mode="replicate"), k[None, None, :, None])
    return x[0, 0]


def _fill_smooth(num, den, sigmas=(1.5, 3, 6, 12, 24, 48, 96)):
    """Normalised convolution across scales: where there is data the result follows it at the finest scale,
    where there is none it is carried in smoothly from further and further away."""
    out = torch.zeros_like(num)
    have = torch.zeros_like(num)
    floor = float(den.max()) * 1e-3
    for sg in sigmas:
        n, dn = _blur(num, sg), _blur(den, sg)
        conf = (dn / floor).clamp(max=1.0) * (1 - have)
        out = out + conf * n / dn.clamp(min=1e-12)
        have = have + conf
    return out / have.clamp(min=1e-6)


@dataclass
class Trough:
    """Focal surface D and half thickness W on a regular (z, s) grid with `cell` mm spacing."""
    D: torch.Tensor
    W: torch.Tensor
    s0: float
    z0: float
    cell: float
    ignored_mm3: float = 0.0  # stray specks of critical labels that were not allowed to shape the slab

    def sample(self, field, s, z):
        """Bilinear lookup of a field at tensors s, z (same shape)."""
        h, w = field.shape
        gx = (s - self.s0) / self.cell / max(w - 1, 1) * 2 - 1
        gz = (z - self.z0) / self.cell / max(h - 1, 1) * 2 - 1
        g = torch.stack([gx, gz], -1).reshape(1, -1, 1, 2)
        return torch.nn.functional.grid_sample(field[None, None], g, mode="bilinear", padding_mode="border",
                                               align_corners=True).reshape(s.shape)


# How strongly each structure pulls the focal surface towards itself (per mm^3).
FOCUS_WEIGHT = {L.PULP_UP: 6.0, L.PULP_LOW: 6.0, L.PULP: 6.0, L.CANAL: 4.0, L.TOOTH_UP: 1.0, L.TOOTH_LOW: 1.0,
                L.METAL: 1.0, L.SMALL_CANAL: 1.0, L.MANDIBLE: 0.04, L.MAXILLA: 0.04}
BONE_REACH = 12.0  # the upper jawbone label is the whole upper skull: only what lies near the arch is jaw


def fit_trough(s, z, d, group, weight, s_range, z_range, cell=1.0, margin=0.75, min_half=4.0, max_depth=30.0,
               smooth=2.5, slope=0.2, speck=1.0, off_focus=12.0, small=150.0):
    """Fit D and W from structure points already expressed in (s, z, d)."""
    dev = s.device
    w_ = int(np.ceil((s_range[1] - s_range[0]) / cell)) + 1
    h_ = int(np.ceil((z_range[1] - z_range[0]) / cell)) + 1
    js = ((s - s_range[0]) / cell).round().long()
    jz = ((z - z_range[0]) / cell).round().long()
    inside = (js >= 0) & (js < w_) & (jz >= 0) & (jz < h_) & (d.abs() < max_depth)
    flat = jz * w_ + js
    fw = torch.zeros(16, device=dev)
    for g, v in FOCUS_WEIGHT.items():
        fw[g] = v
    pw = fw[group] * weight * inside * ((group != L.MAXILLA) | (d.abs() < BONE_REACH))
    num = torch.zeros(h_ * w_, device=dev).index_add_(0, flat[inside], (pw * d)[inside]).reshape(h_, w_)
    den = torch.zeros(h_ * w_, device=dev).index_add_(0, flat[inside], pw[inside]).reshape(h_, w_)
    D = _fill_smooth(num, den)
    D = _blur(D, smooth / cell)
    trough = Trough(D, torch.zeros_like(D), s_range[0], z_range[0], cell)
    crit = inside & torch.isin(group, torch.tensor(L.CRITICAL, device=dev))
    # A stray speck of segmentation (a few voxels labelled as a tooth, far from it) must not be allowed to thicken
    # the slab by centimetres: only structure with at least `speck` mm^3 within 1.5 mm of it has a say.
    nd = int(2 * max_depth / cell) + 1
    jd = ((d + max_depth) / cell).long().clamp(0, nd - 1)
    cells3 = (flat * nd + jd)[crit]
    volume = torch.zeros(h_ * w_ * nd, device=dev).index_add_(0, cells3, weight[crit]).reshape(1, 1, h_, w_, nd)
    around = torch.nn.functional.avg_pool3d(volume, 3, 1, 1, divisor_override=1).reshape(-1)
    solid = around[cells3] >= speck
    trough.ignored_mm3 = float(weight[crit][~solid].sum())
    crit = crit.clone()
    crit[crit.clone()] = solid
    need = (d[crit] - trough.sample(D, s[crit], z[crit])).abs()
    # Nor may a small piece lying far off the focal surface: a streak of false metal in the cheek, 2 cm in front of
    # the teeth, would make the whole image hazy. Beyond `off_focus` mm only groups of at least `small` mm^3 (less
    # than the smallest tooth: an impacted or displaced tooth still counts) are followed.
    off = need > off_focus
    if off.any():
        groups, n = label((volume.reshape(h_, w_, nd) > 0).cpu().numpy(), structure=np.ones((3, 3, 3)))
        size = np.bincount(groups.ravel(), weights=volume.reshape(-1).cpu().numpy(), minlength=n + 1)
        minor = torch.from_numpy(size[groups.ravel()] < small).to(dev)[cells3[solid]] & off
        trough.ignored_mm3 += float(weight[crit][minor].sum())
        crit = crit.clone()
        crit[crit.clone()] = ~minor
        need = need[~minor]
    req = torch.zeros(h_ * w_, device=dev).scatter_reduce_(0, flat[crit], need, "amax").reshape(h_, w_)
    # Smooth upper envelope of the requirement: it may only fall off at `slope` mm per mm away from the structures
    # that need it, so the slab never changes thickness abruptly (which would show as patches in the image).
    W = torch.nn.functional.max_pool2d(req[None, None], 3, 1, 1).clamp(min=min_half)
    for _ in range(int(np.ceil(float(W.max()) / (slope * cell)))):
        W = torch.maximum(W, torch.nn.functional.max_pool2d(W, 3, 1, 1) - slope * cell)
    trough.W = _blur(W[0, 0], 1.5) + margin + 1.5 * slope * cell
    return trough
