"""From a volume and its segmentation to panoramic images."""
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, label

from . import labels as L
from .geometry import (Arch, Trough, _extend, _smooth_open, _straighten_ends, extract_points, fit_arch, fit_trough, frame_from_tilt, occlusal_tilt,
                       refine_arch, rotate)

# What the arch curve follows, seen from above (weight per mm^3). The sinuses sit above the posterior upper teeth:
# a faint hint of where the upper arch is when nothing else is left of it.
ARCH_WEIGHT = {L.TOOTH_UP: 1.0, L.TOOTH_LOW: 1.0, L.PULP_UP: 1.0, L.PULP_LOW: 1.0, L.PULP: 1.0, L.METAL: 1.0,
               L.CANAL: 1.0, L.MANDIBLE: 0.15, L.SINUS: 0.02}
RIDGE_WEIGHT, RIDGE_BAND, RIDGE_REACH = 0.15, 6.0, 15.0
RAMUS_REACH = 35.0  # mm of lower jawbone shown behind the last tooth or canal
PITCH = 8.0  # degrees of chin-down tip after levelling: the bite line of a conventional panoramic


def _cells(xy, w, extra=None):
    """Accumulate weighted points (tensors) on a 1 mm grid. Returns cell centres, weights (and summed extra)."""
    cell = torch.floor(xy).long()
    lo = cell.min(0).values
    size = cell.max(0).values - lo + 1
    flat = (cell[:, 0] - lo[0]) * size[1] + (cell[:, 1] - lo[1])
    acc = torch.zeros(int(size[0] * size[1]), device=xy.device).index_add_(0, flat, w)
    nz = torch.nonzero(acc).squeeze(1)
    centres = torch.stack([nz // size[1] + lo[0], nz % size[1] + lo[1]], 1).float() + 0.5
    out = [centres.cpu().numpy().astype(np.float64), acc[nz].cpu().numpy().astype(np.float64)]
    if extra is not None:
        out.append(torch.zeros_like(acc).index_add_(0, flat, extra)[nz].cpu().numpy())
    return out


def _drop_specks(xy, w, reach=8.0, keep=0.02):
    """Mask of the evidence cells worth following: groups of cells (joined across gaps of up to 2 * reach mm) that
    hold at least `keep` of the total weight. A lone tooth passes, a stray fragment of segmentation does not."""
    ij = np.floor(xy).astype(int)
    lo = ij.min(0) - int(reach) - 1
    shape = ij.max(0) - lo + int(reach) + 2
    occ = np.zeros(shape, bool)
    occ[tuple((ij - lo).T)] = True
    lab, n = label(distance_transform_edt(~occ) <= reach)
    if n <= 1:
        return np.ones(len(w), bool)
    of = lab[tuple((ij - lo).T)]
    total = np.bincount(of, weights=w, minlength=n + 1)
    return total[of] >= keep * w.sum()


def _ridge_evidence(arch, q, bin_mm=2.0):
    """Upper-jawbone points (frame coordinates) on the alveolar ridge: within reach of the arch, in the lowest
    few millimetres of bone found there."""
    ext = Arch(_extend(arch.xy, 30.0, arch.step), arch.step)
    s, d = ext.project(q[:, :2])
    near = d.abs() < RIDGE_REACH
    if int(near.sum()) < 100:
        return None
    s, z, q = s[near], q[near, 2], q[near]
    nb = int(np.ceil(ext.length / bin_mm))
    b = (s / bin_mm).long().clamp(0, nb - 1)
    low = torch.full((nb,), -1e9, device=q.device).scatter_reduce_(0, b, z, "amax")
    lowest = low.cpu().numpy()
    have = lowest > -1e8
    if have.sum() < 3:
        return None
    lowest = np.interp(np.arange(nb), np.flatnonzero(have), lowest[have])
    lowest = torch.as_tensor(gaussian_filter1d(lowest, 3.0, mode="nearest"), dtype=torch.float32, device=q.device)
    return q[z > lowest[b] - RIDGE_BAND]



@dataclass
class Geometry:
    """Everything needed to map a panoramic pixel to the scan: p = c0 + R^T (arch(s) + d n(s), z)."""
    R: np.ndarray          # (3, 3) rows = frame axes in scan mm coordinates (x, y, z)
    c0: np.ndarray         # (3,) frame origin, scan mm
    arch: Arch             # s = 0 at its first sample
    trough: Trough
    z_range: tuple
    info: dict = field(default_factory=dict)

    def to_scan(self, s, z, d=None):
        """Scan coordinates (x, y, z in mm, array axes order x, y, z) of panoramic positions: s mm along the arch,
        z mm down the frame, at depth d mm from the arch (default: on the focal surface)."""
        s, z = np.atleast_1d(np.asarray(s, float)), np.atleast_1d(np.asarray(z, float))
        if d is None:
            tr = self.trough
            d = tr.sample(tr.D, torch.as_tensor(s, dtype=torch.float32, device=tr.D.device),
                          torch.as_tensor(z, dtype=torch.float32, device=tr.D.device)).cpu().numpy()
        xy, n = self.arch.at(s)
        q = np.column_stack([xy + np.asarray(d)[:, None] * n, z])
        return q @ self.R + self.c0


def _far_fragments(pts, join=6.0, far=25.0, small=150.0, share=0.02, cell=2.0):
    """Critical points that belong to no dentition, and those of the dentition proper (two masks).

    In a scan of the whole head the network labels bits of the ear region, of the skull base and of the spine as
    teeth, canals or metal, behind the jaws. The critical points are grouped (joined across gaps of up to `join`
    mm); the groups of at least `small` mm^3 (less than the smallest tooth), or of at least `share` of all there
    is when there is little, are the dentition proper. A smaller group is left out when, seen from above, it lies
    more than `far` mm outside the footprint of the dentition proper: a real fragment (a root tip, a lingual
    canal, the crowns of the other jaw cut by the edge of the scan) lies over the arch."""
    crit = pts.of(*L.CRITICAL)
    out, proper = torch.zeros_like(crit), crit.clone()
    if not crit.any():
        return out, proper
    ij = np.floor(pts.xyz[crit].cpu().numpy() / cell).astype(int)
    ij -= ij.min(0) - 3
    occ = np.zeros(ij.max(0) + 4, bool)
    occ[tuple(ij.T)] = True
    lab, n = label(distance_transform_edt(~occ) * cell <= join / 2)
    if n <= 1:
        return out, proper
    of = lab[tuple(ij.T)]
    vol = np.bincount(of, weights=pts.weight[crit].cpu().numpy(), minlength=n + 1)
    big = vol >= min(small, share * vol.sum())
    big[vol.argmax()] = True
    gap = np.full(n + 1, np.inf)  # per group: horizontal distance (mm) from the footprint of the dentition proper
    np.minimum.at(gap, of, (distance_transform_edt(~big[lab].any(2)) * cell)[tuple(ij[:, :2].T)])
    out[crit] = torch.from_numpy(~big[of] & (gap[of] > far)).to(out.device)
    proper[crit] = torch.from_numpy(big[of]).to(out.device)
    return out, proper


def _jaw_mask(pts, jaw):
    """The structures of one jaw. Bridges, crowns and implants have no jaw in the label set: they go with the jaw
    whose teeth (or bone) they are level with."""
    mine, other = (L.UPPER, L.LOWER) if jaw == "upper" else (L.LOWER, L.UPPER)
    z = pts.xyz[:, 2]

    def level(groups):
        teeth = pts.of(*[g for g in groups if g in (L.TOOTH_UP, L.TOOTH_LOW)])
        m = teeth if teeth.any() else pts.of(*[g for g in groups if g in (L.MAXILLA, L.MANDIBLE)])
        return float(z[m].median()) if m.any() else None

    keep = pts.of(*mine)
    metal = pts.of(L.METAL, L.PULP)
    a, b = level(mine), level(other)
    if a is not None and b is not None:
        metal &= (z - a).abs() < (z - b).abs()
    elif a is None and b is not None:
        metal &= False
    return keep | metal


def build_geometry(seg, spacing, device, jaw="both", tilt=True, min_slab=8.0, pitch=None):
    """seg: (Z, Y, X) uint8 label array in the canonical layout (z down, y back, x to the patient's right).

    jaw: "both", or "upper" / "lower" to build the panoramic around one jaw only, in that jaw's own occlusal frame.
    tilt: level the occlusal plane (estimated from the teeth); False keeps the head as it sat in the scanner.
    pitch: degrees by which the head is then tipped chin-down (front of the bite lower than the back). Default:
    PITCH, the position of a conventional panoramic, for a levelled image of both jaws; 0 with tilt=False and for
    one jaw (tipping a single jaw brings the teeth of the other into the corners of its image).
    min_slab: thickness (mm) of the sampled slab where no structure asks for more.

    Two frames are used. The arch curve and where it ends are found in the levelled head (looking straight down on
    the bite plane, where the dentition is a clean horseshoe): they are anatomy, and must not depend on how the head
    is then viewed. The image is built in the viewing frame (levelled and tipped, or as scanned): the same curve
    seen along that frame's vertical, with the focal surface and the slab fitted there."""
    info = {}
    pts = extract_points(seg, spacing, device)
    far, proper = _far_fragments(pts)
    if jaw != "both":
        mine = _jaw_mask(pts, jaw)
        pts, far, proper = pts.where(mine), far[mine], proper[mine]
    stray, pts, proper = pts.where(far), pts.where(~far), proper[~far]  # stray: counted, but shaping nothing
    if not proper.any():
        proper = pts.of(*L.CRITICAL)
    if len(pts.xyz) == 0:
        raise ValueError("the segmentation is empty" if jaw == "both" else f"no {jaw} jaw in the segmentation")
    ab, n_teeth = occlusal_tilt(pts)
    info["tilt_deg"] = float(np.degrees(np.arctan(np.linalg.norm(ab))))
    info["tilt_teeth"] = n_teeth
    # how the head sat in the scanner: + pitch = chin down (the bite line would smile), + roll = patient's right lower
    info["scan_pitch_deg"] = float(np.degrees(np.arctan(-ab[1])))
    info["scan_roll_deg"] = float(np.degrees(np.arctan(ab[0])))
    R_fit = frame_from_tilt(ab)  # the levelled head
    R = R_fit if tilt else np.eye(3)  # the viewing frame
    pitch = (PITCH if tilt and jaw == "both" else 0.0) if pitch is None else float(pitch)
    if pitch:
        c, s_ = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
        R = np.array([[1.0, 0.0, 0.0], [0.0, c, s_], [0.0, -s_, c]]) @ R
    info["pitch_deg"] = pitch
    info["levelled"] = bool(tilt)
    c0 = pts.xyz.mean(0).cpu().numpy().astype(np.float64)
    q_fit = rotate(pts.xyz - torch.as_tensor(c0, dtype=torch.float32, device=device), R_fit.T)
    same_frame = np.allclose(R, R_fit)
    q = q_fit if same_frame else rotate(pts.xyz - torch.as_tensor(c0, dtype=torch.float32, device=device), R.T)

    # arch evidence, accumulated on a 1 mm horizontal grid
    aw = torch.zeros(16, device=device)
    for g, v in ARCH_WEIGHT.items():
        aw[g] = v
    w = aw[pts.group] * pts.weight
    use = w > 0
    upper_bone = pts.of(L.MAXILLA)
    if use.any():
        side = torch.as_tensor(L.SIDE_OF.astype(np.float32), device=device)[pts.label[use]] * w[use]
        cxy, cw, cside = _cells(q_fit[use, :2], w[use], side)
        z_curve = float((q_fit[use, 2] * w[use]).sum() / w[use].sum())  # height of the plane the curve is drawn in
        solid = _drop_specks(cxy, cw)
        cxy, cw, cside = cxy[solid], cw[solid], cside[solid]
        arch = fit_arch(cxy, cw, np.sign(cside), log=info)
    elif upper_bone.any():
        # nothing but upper jawbone: start from its lowest slab, the alveolar process in a dental field of view
        zb = q_fit[upper_bone, 2]
        slab = q_fit[upper_bone][zb > torch.quantile(zb[:: max(1, len(zb) // 500_000)], 0.995) - 8.0]
        z_curve = float(slab[:, 2].mean())
        cxy, cw = _cells(slab[:, :2], torch.full((len(slab),), 1.0, device=device))
        solid = _drop_specks(cxy, cw)
        cxy, cw = cxy[solid], cw[solid]
        arch = fit_arch(cxy, cw, np.zeros(len(cw)), log=info)
        info["arch_from"] = "upper jawbone only"
    else:
        raise ValueError("no teeth, canals or jawbones in the segmentation: nothing to build a panoramic around")
    if upper_bone.any():
        # Where teeth and mandible leave the arch undetermined, follow the upper alveolar ridge. The ridge is looked
        # for near the current curve, so a few rounds let the curve walk onto it.
        for _ in range(3):
            ridge = _ridge_evidence(arch, q_fit[upper_bone])
            if ridge is None or not len(ridge):
                break
            rxy, rw = _cells(ridge[:, :2], torch.full((len(ridge),), RIDGE_WEIGHT, device=device))
            arch = refine_arch(arch, cxy, cw, extra=(rxy, rw))
    info["min_radius"] = float(1 / max(np.abs(arch.curvature).max(), 1e-6))

    # The slab must stay on the near side of the arch's centre of curvature, where the rays of neighbouring
    # columns have not met yet. If some structure lies deeper than that, flatten the curve and fit again.
    fitted, sigma = arch, 6.0
    crit = pts.of(*L.CRITICAL)
    below = 3.0 if jaw == "upper" else 12.0  # margin under the upper teeth when there is no mandible to show
    for attempt in range(6):
        arch = fitted if attempt == 0 else Arch(
            _straighten_ends(_smooth_open(fitted.xy, sigma / fitted.step), fitted.step, trim=4.0), fitted.step)
        # extent along the arch: everything that matters, plus a margin
        pad = 40.0
        ext = Arch(_extend(arch.xy, pad, arch.step), arch.step)
        s, d = ext.project(q_fit[:, :2])
        span = pts.of(*L.CRITICAL, L.MANDIBLE) & (d.abs() < 25)
        if span.any():
            sub = s[span][:: max(1, int(span.sum()) // 500_000)]
            s_lo, s_hi = float(torch.quantile(sub, 0.001)) - 4.0, float(torch.quantile(sub, 0.999)) + 4.0
            if (span & proper).any():
                # the jawbone is followed up its ramus, not beyond: in a scan of the whole head its label runs on
                # into the skull base
                sub = s[span & proper][:: max(1, int((span & proper).sum()) // 500_000)]
                s_lo = max(s_lo, float(torch.quantile(sub, 0.001)) - RAMUS_REACH)
                s_hi = min(s_hi, float(torch.quantile(sub, 0.999)) + RAMUS_REACH)
        else:  # bone only: the fitted curve is the extent
            s_lo, s_hi = pad - 4.0, pad + arch.length + 4.0
        a = int(np.clip(np.floor(s_lo / arch.step), 0, len(ext.xy) - 2))
        b = int(np.clip(np.ceil(s_hi / arch.step), a + 1, len(ext.xy) - 1))
        arch = Arch(ext.xy[a:b + 1], arch.step)
        s = s - a * arch.step
        if not same_frame:
            # the same curve, drawn at the height of the dentition, seen along the viewing frame's vertical. Point
            # for point: every column of the image keeps facing the anatomy it faces in the levelled view
            seen = np.column_stack([arch.xy, np.full(len(arch.xy), z_curve)]) @ (R @ R_fit.T).T
            arch = Arch(seen[:, :2], arch.step)
            s, d = arch.project(q[:, :2])

        # vertical extent: from above the upper roots (sinuses included, when segmented) to below the chin
        zq = q[:, 2]
        along = (d.abs() < 25) & (s >= 0) & (s <= arch.length)  # what the panoramic can show at all
        core = pts.of(*L.CRITICAL, L.MANDIBLE) & along
        if core.any():
            z_ref = zq[crit & along] if (crit & along).any() else zq[core]
            z_top = float(z_ref.min())
            z_bot = float(zq[core].max()) + (5.0 if (pts.of(L.MANDIBLE) & along).any() else below)
        else:  # upper jawbone and sinuses only: around the alveolar ridge
            near = (d.abs() < RIDGE_REACH) & upper_bone & (s > 0) & (s < arch.length)
            z_low = float(torch.quantile(zq[near][:: max(1, int(near.sum()) // 500_000)], 0.995)) if near.any() \
                else float(zq.max())
            z_top, z_bot = z_low - 10.0, z_low + 12.0
        z_range = (max(float(zq[along].min() if along.any() else zq.min()) - 3.0, z_top - 45.0), z_bot)
        trough = fit_trough(s, zq, d, pts.group, pts.weight, (0.0, arch.length), z_range, min_half=min_slab / 2)

        kappa = torch.as_tensor(np.interp(trough.s0 + np.arange(trough.D.shape[1]) * trough.cell,
                                          np.arange(len(arch.xy)) * arch.step,
                                          gaussian_filter1d(arch.curvature, 3.0 / arch.step, mode="nearest")),
                                dtype=torch.float32, device=device)
        inner = ((trough.W - trough.D).amax(0) * kappa.clamp(min=0)).max()
        outer = ((trough.W + trough.D).amax(0) * (-kappa).clamp(min=0)).max()
        # ... and so must the bone and the teeth themselves: points near the centre of curvature belong to no
        # single column, and the focal surface cannot follow them (a chin far behind the incisors, typically)
        at = (s / arch.step).long().clamp(0, len(arch.xy) - 1)
        reach = (-d * torch.as_tensor(gaussian_filter1d(arch.curvature, 3.0 / arch.step, mode="nearest"),
                                      dtype=torch.float32, device=device)[at])[core]
        deep = torch.quantile(reach[:: max(1, len(reach) // 500_000)], 0.98) if len(reach) else inner
        info["fold_use"] = float(max(inner, outer, deep))  # 1 = the slab reaches the centre of curvature
        info["arch_smoothing"] = sigma if attempt else 0.0
        if info["fold_use"] < 0.85:
            break
        sigma *= 1.5
    if crit.any():
        sc, zc, dc = s[crit], zq[crit], d[crit]
        if len(stray.xyz):
            qs = rotate(stray.xyz - torch.as_tensor(c0, dtype=torch.float32, device=device), R.T)
            ss, ds = arch.project(qs[:, :2])
            sc, zc, dc = torch.cat([sc, ss]), torch.cat([zc, qs[:, 2]]), torch.cat([dc, ds])
        covered = ((dc - trough.sample(trough.D, sc, zc)).abs() <= trough.sample(trough.W, sc, zc)) \
            & (sc >= 0) & (sc <= arch.length) & (zc >= z_range[0]) & (zc <= z_range[1])
        info["coverage"] = float(covered.float().mean())
        info["uncovered_mm3"] = float((~covered).sum() * pts.weight[crit][0])
    info["stray_mm3"] = trough.ignored_mm3 + float(stray.weight.sum())
    info["half_thickness_max"] = float(trough.W.max())
    info["arch_length"] = arch.length  # of the part shown: the width of the image in mm
    return Geometry(R, c0, arch, trough, z_range, info)


PRIORITY = np.zeros(256, np.uint8)
for _ids, _p in (([5, 6, 7], 1), ([1, 2], 2), (list(range(11, 49)), 3), ([8, 9, 10], 4), ([3, 4, 103, 104, 105], 5),
                 ([50, *range(111, 149)], 6)):
    PRIORITY[_ids] = _p


STYLES = ("xray", "mean", "mip", "slice")


@torch.no_grad()
def render(volume, spacing, geom, pixel=0.25, styles=("xray",), seg=None, slice_mm=1.5, depth_step=None,
           rows_per_chunk=48):
    """Sample the slab and reduce it along the depth of each ray.

    volume: (Z, Y, X) float tensor on the device, shifted so that 0 is the darkest value (air).
    styles:  xray  mean weighted towards the focal surface (sharp where it matters, everything in the slab shows)
             mean  plain average over the slab (classic ray-sum reconstruction)
             mip   maximum over the slab
             slice thin curved section (slice_mm thick) on the focal surface, through the pulps
    Returns ({style: (H, W) float tensor}, valid (H, W) fraction of each ray inside the scan, labels or None)."""
    dev = volume.device
    Z, Y, X = volume.shape
    arch, tr = geom.arch, geom.trough
    s = np.arange(0, arch.length + 1e-6, pixel)
    z = np.arange(geom.z_range[0], geom.z_range[1] + 1e-6, pixel)
    bxy, nrm = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in arch.at(s))
    st = torch.as_tensor(s, dtype=torch.float32, device=dev)
    zt = torch.as_tensor(z, dtype=torch.float32, device=dev)
    c0 = torch.as_tensor(geom.c0, dtype=torch.float32, device=dev)
    scale = torch.tensor([2 / (spacing[2] * (X - 1)), 2 / (spacing[1] * (Y - 1)), 2 / (spacing[0] * (Z - 1))],
                         device=dev)
    depth_step = depth_step or 0.5 * min(spacing)
    K = int(np.ceil(2 * float(tr.W.max()) / depth_step)) | 1
    tau = torch.linspace(-1, 1, K, device=dev)
    focus = torch.exp(-0.5 * (tau / 0.5) ** 2)
    ks = max(1, int(np.ceil(slice_mm / depth_step))) | 1
    thin = torch.linspace(-slice_mm / 2, slice_mm / 2, ks, device=dev) if ks > 1 else torch.zeros(1, device=dev)
    out = {k: [] for k in styles}
    valid, labels = [], ([] if seg is not None else None)
    vol5 = volume[None, None]
    seg5 = seg[None, None].float() if seg is not None else None
    prio = torch.as_tensor(PRIORITY, device=dev)

    def sample(t, zz):
        """Scan values along depths t (r, S, k) at heights zz (r,), and which samples are inside the scan."""
        q = torch.stack([bxy[None, :, None, 0] + t * nrm[None, :, None, 0],
                         bxy[None, :, None, 1] + t * nrm[None, :, None, 1],
                         zz[:, None, None].expand_as(t)], -1)
        g = ((rotate(q, geom.R) + c0) * scale - 1)[None]
        inside = (g[0].abs() <= 1).all(-1)
        return F.grid_sample(vol5, g, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0], inside, g

    for a in range(0, len(zt), rows_per_chunk):
        zz = zt[a:a + rows_per_chunk]
        ss, zg = torch.meshgrid(st, zz, indexing="xy")
        D, W = tr.sample(tr.D, ss, zg), tr.sample(tr.W, ss, zg)
        v, inside, g = sample(D[..., None] + W[..., None] * tau, zz)
        n = inside.sum(-1).clamp(min=1)
        valid.append(inside.float().mean(-1))
        for k in styles:
            if k == "mean":
                out[k].append(v.sum(-1) / n)
            elif k == "xray":
                out[k].append((v * focus).sum(-1) / (inside * focus).sum(-1).clamp(min=1e-6))
            elif k == "mip":
                out[k].append(v.amax(-1))
            elif k == "slice":
                vs, ins, _ = sample(D[..., None] + thin, zz)
                out[k].append(vs.sum(-1) / ins.sum(-1).clamp(min=1))
            else:
                raise ValueError(f"unknown style {k!r}, choose from {STYLES}")
        if seg is not None:
            lab = F.grid_sample(seg5, g[:, :, :, ::2], mode="nearest", padding_mode="zeros",
                                align_corners=True)[0, 0].long()
            best = prio[lab].argmax(-1, keepdim=True)
            labels.append(lab.gather(-1, best)[..., 0].to(torch.uint8))
    return ({k: torch.cat(v) for k, v in out.items()}, torch.cat(valid),
            torch.cat(labels) if labels is not None else None)
