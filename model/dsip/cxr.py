"""Classical features for chest X-rays (tuberculosis): find the lung fields, then measure
intensity, texture and frequency content inside them.

Lung fields (``lung_mask``): on a 256 x 256 copy (CLAHE, then a strong blur so the ribs don't cut
the lungs into strips), the lungs are the large DARK regions that do
not touch the image border (air outside the body touches the border). Otsu threshold, remove
border-connected regions, morphological opening, keep the two largest regions, fill holes.
When that finds nothing sensible, a central ellipse is used and ``lung_found`` is 0.

Features (``extract``), all inside the lungs and after stretching the image's own 1st-99th
percentile to 0-1 (so overall exposure, which differs between hospitals, matters less):

* shape: lung area, left/right area balance
* intensity: mean, spread, percentiles, skewness, kurtosis, histogram entropy
* zones: upper minus lower third (TB favours the upper lobes), left vs right difference
  (TB is often on one side)
* texture: GLCM (contrast ... entropy) and a uniform LBP histogram
* frequency: share of Fourier energy in low / mid / high bands (consolidation smooths,
  nodules and cavities add mid frequencies)
* edges and spots: Sobel and Laplacian, white/black top-hat (bright nodules, dark cavities)
"""

from __future__ import annotations

import cv2
import numpy as np

from dsip.features import _glcm, _glcm_props

SIZE = 256
GLCM_LEVELS = 16
BLUR_SIGMA = 4  # px at SIZE 256, before thresholding: bridges the ribs
ERODE = 21  # px at SIZE 256: separates the lungs from the air outside the body
LBP_BINS = 10  # uniform LBP with 8 neighbours: 9 uniform patterns + 1 "other"

FEATURE_NAMES = [
    "lung_found", "lung_area", "lung_lr_balance",
    "int_mean", "int_std", "int_p10", "int_p50", "int_p90", "int_skew", "int_kurt", "int_entropy",
    "zone_upper_minus_lower", "zone_upper_std_minus_lower", "lr_mean_diff", "lr_std_diff",
    "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity", "glcm_energy", "glcm_correlation", "glcm_entropy",
    *[f"lbp_{i}" for i in range(LBP_BINS)],
    "fft_low", "fft_mid", "fft_high",
    "sobel_mean", "laplacian_var",
    "tophat_white_mean", "tophat_white_frac", "tophat_black_mean", "tophat_black_frac",
]  # fmt: skip


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)


def _central_ellipse(shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    h, w = shape
    cv2.ellipse(m, (w // 2, int(h * 0.48)), (int(w * 0.36), int(h * 0.36)), 0, 0, 360, 1, -1)
    return m.astype(bool)


def lung_mask(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Boolean lung mask of a SIZE x SIZE greyscale image, and whether segmentation worked."""
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    # strong blur: in edge-enhanced X-rays (Shenzhen) the bright ribs cut each lung into thin
    # strips that the erosion below would wipe out
    g = cv2.GaussianBlur(g, (0, 0), BLUR_SIGMA)
    _, dark = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = dark.shape
    # Erode hard so the lungs come apart from the air outside the body (they often touch at
    # the image edge), drop the cores that touch the border, keep the biggest core in each
    # half of the image, then grow them back inside the original dark region.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE, ERODE))
    core = cv2.erode(dark, k)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(core, connectivity=4)
    best = {0: (0, 0), 1: (0, 0)}  # image half -> (area, label)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1 or area < 0.004 * h * w:
            continue
        side = int(cent[i][0] >= w / 2)
        if area > best[side][0]:
            best[side] = (area, i)
    keep = [i for _, i in best.values() if i]
    if not keep:
        return _central_ellipse(dark.shape), False
    m = cv2.dilate(np.isin(lab, keep).astype(np.uint8), k) & dark
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    if not 0.08 <= m.mean() <= 0.6:
        return _central_ellipse(dark.shape), False
    # Fill each lung's convex hull: the dark-pixel mask leaves out bright opacities (exactly
    # what TB causes) wherever they sit at the lung's edge, and features must see them.
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    for c in contours:
        if cv2.contourArea(c) >= 0.004 * h * w:
            cv2.drawContours(filled, [cv2.convexHull(c)], -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool), True


def _lbp(g: np.ndarray) -> np.ndarray:
    """Uniform LBP code (0-9) per pixel, 8 neighbours at radius 1 (border pixels get 9)."""
    c = g[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = np.stack([(g[1 + dy : g.shape[0] - 1 + dy, 1 + dx : g.shape[1] - 1 + dx] >= c) for dy, dx in offsets])
    transitions = (bits != np.roll(bits, 1, axis=0)).sum(0)
    ones = bits.sum(0)
    code = np.where(transitions <= 2, ones, 9)
    out = np.full(g.shape, 9, np.int64)
    out[1:-1, 1:-1] = code
    return out


def _moments(v: np.ndarray) -> tuple[float, float]:
    sd = v.std()
    if sd < 1e-9:
        return 0.0, 0.0
    z = (v - v.mean()) / sd
    return float((z**3).mean()), float((z**4).mean() - 3.0)


def _fft_bands(x: np.ndarray, mask: np.ndarray) -> list[float]:
    # fill outside the lungs with the lung mean so the mask edge doesn't dominate the spectrum
    f = np.where(mask, x, x[mask].mean())
    f = f - f.mean()
    p = np.abs(np.fft.fftshift(np.fft.fft2(f))) ** 2
    h, w = p.shape
    yy, xx = np.ogrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    total = p[r > 0].sum() or 1.0
    return [float(p[(r > lo) & (r <= hi)].sum() / total) for lo, hi in ((0, 0.1), (0.1, 0.35), (0.35, 1.5))]


def extract(img: np.ndarray) -> np.ndarray:
    """Feature vector (len(FEATURE_NAMES)) of one chest X-ray (any size, grey or BGR)."""
    g = cv2.resize(to_gray(img), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    mask, found = lung_mask(g)
    lo, hi = np.percentile(g, [1, 99])
    x = np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1).astype(np.float32)
    v = x[mask]

    # shape: split left/right at the image centre
    half = SIZE // 2
    left, right = mask.copy(), mask.copy()
    left[:, half:], right[:, :half] = False, False
    la, ra = left.sum(), right.sum()
    shape = [float(found), float(mask.mean()), float(min(la, ra) / max(la, ra, 1))]

    hist = np.histogram(v, bins=32, range=(0, 1))[0].astype(np.float64)
    hist /= hist.sum() or 1
    nz = hist[hist > 0]
    skew, kurt = _moments(v)
    p10, p50, p90 = np.percentile(v, [10, 50, 90])
    intensity = [float(v.mean()), float(v.std()), float(p10), float(p50), float(p90), skew, kurt, float(-(nz * np.log2(nz)).sum())]

    rows = np.nonzero(mask.any(1))[0]
    top, bottom = rows.min(), rows.max() + 1
    third = max(1, (bottom - top) // 3)
    upper, lower = mask.copy(), mask.copy()
    upper[top + third :], lower[: bottom - third] = False, False
    zu, zl = x[upper] if upper.any() else v, x[lower] if lower.any() else v
    zl_ = x[left] if la else v
    zr_ = x[right] if ra else v
    zones = [float(zu.mean() - zl.mean()), float(zu.std() - zl.std()), float(abs(zl_.mean() - zr_.mean())), float(abs(zl_.std() - zr_.std()))]

    q = np.minimum((x * GLCM_LEVELS).astype(np.int64), GLCM_LEVELS - 1)
    glcm = _glcm_props(_glcm(q, mask, GLCM_LEVELS))

    codes = _lbp((x * 255).astype(np.uint8))[mask]
    lbp = np.bincount(codes, minlength=LBP_BINS)[:LBP_BINS].astype(np.float64)
    lbp = list(lbp / (lbp.sum() or 1))

    fft = _fft_bands(x, mask)

    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
    edges = [float(np.hypot(gx, gy)[mask].mean()), float(cv2.Laplacian(x, cv2.CV_32F)[mask].var())]

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    white = cv2.morphologyEx(x, cv2.MORPH_TOPHAT, k)[mask]
    black = cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, k)[mask]
    spots = [float(white.mean()), float((white > 0.08).mean()), float(black.mean()), float((black > 0.08).mean())]

    out = np.asarray(shape + intensity + zones + glcm + lbp + fft + edges + spots, np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
