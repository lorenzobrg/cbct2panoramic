"""From sampled intensities to a displayable image."""
import numpy as np
import torch

from .geometry import _blur

# sharpening (unsharp mask amount) that suits each style
SHARPEN = {"xray": 0.8, "mean": 0.5, "mip": 0.0, "slice": 0.0}
# display gamma: a maximum projection is bright everywhere there is bone, a steeper curve lets the teeth stand out
GAMMA = {"xray": 1.0, "mean": 1.0, "mip": 1.6, "slice": 1.0}


def _quantiles(x, qs):
    x = x.flatten()
    x = x[:: max(1, len(x) // 2_000_000)]
    return torch.quantile(x.float(), torch.tensor(qs, device=x.device)).tolist()


def to_display(img, valid, pixel, sharpen=0.0, window=None, gamma=1.0, bits=8):
    """(H, W) float tensor -> uint8 / uint16 array. Rays that are mostly outside the scan are black.

    window: (low, high) in scan intensity units; default: from the image itself, robust to metal.
    sharpen: unsharp-mask amount (radius 1.5 mm). gamma < 1 brightens the soft tissue."""
    ok = valid > 0.5
    if sharpen > 0:
        sigma = 1.5 / pixel
        m = ok.float()
        low = _blur(img * m, sigma) / _blur(m, sigma).clamp(min=1e-3)
        img = img + sharpen * (img - low)
    if window is None:
        ref = img[ok] if ok.any() else img
        lo, hi = _quantiles(ref, [0.005, 0.998])
    else:
        lo, hi = window
    x = ((img - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
    if gamma != 1.0:
        x = x ** gamma
    x = x * ok
    top = 255 if bits == 8 else 65535
    return (x * top).round().cpu().numpy().astype(np.uint8 if bits == 8 else np.uint16)


def crop_box(valid):
    """Bounding box (r0, r1, c0, c1) of the rays that touch the scan."""
    ok = (valid > 0.02).cpu().numpy()
    rows, cols = np.flatnonzero(ok.any(1)), np.flatnonzero(ok.any(0))
    if not len(rows):
        return 0, ok.shape[0], 0, ok.shape[1]
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


def _palette():
    pal = np.zeros((256, 3), np.uint8)
    pal[1], pal[2] = (80, 110, 200), (200, 130, 80)
    pal[[3, 4]] = (255, 235, 0)
    pal[[5, 6]] = (70, 170, 90)
    pal[7] = (60, 150, 150)
    pal[[8, 9, 10]] = (255, 0, 255)
    pal[[103, 104, 105]] = (255, 170, 0)
    hues = [(255, 99, 71), (255, 165, 0), (240, 230, 80), (124, 220, 90), (64, 224, 208), (90, 160, 255),
            (170, 120, 255), (255, 120, 200)]
    for q in (1, 2, 3, 4):
        for i in range(1, 9):
            pal[q * 10 + i] = hues[(i - 1 + (q % 2) * 4) % 8]
            pal[100 + q * 10 + i] = (255, 40, 40)
    pal[50] = (255, 40, 40)
    return pal


PALETTE = _palette()
ALPHA = np.full(256, 0.45, np.float32)
ALPHA[0] = 0
ALPHA[[1, 2, 5, 6, 7]] = 0.22


def overlay(gray, labels):
    """Colour the structures over a uint8 panoramic. labels: (H, W) uint8 array of ToothFairy3 ids."""
    g = np.repeat(gray[..., None].astype(np.float32), 3, 2)
    a = ALPHA[labels][..., None]
    return (g * (1 - a) + PALETTE[labels] * a).round().astype(np.uint8)
