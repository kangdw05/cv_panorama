"""
Step 1 — key-point detection.

    detect(gray, method)   the step function: method "harris" or "sift"
    detect_harris          fixed-scale Harris corners
    detect_sift            Gaussian scale space -> DoG -> 26-neighbour extrema -> contrast threshold
"""
from dataclasses import dataclass

import numpy as np

from .config import SiftConfig, LECTURE
from .filters import gaussian_blur, gradients, local_max_mask
from .keypoints import Keypoints


def detect(gray, method="sift", **kwargs):
    """Detection step. method="harris" -> detect_harris(gray, **kwargs);
    method="sift" -> detect_sift(gray, **kwargs). Returns Keypoints in input-image coordinates."""
    if method == "harris":
        return detect_harris(gray, **kwargs)
    if method == "sift":
        return detect_sift(gray, **kwargs)
    raise ValueError(f"unknown detector '{method}' (harris or sift)")


def detect_harris(gray, sigma_d=1.0, sigma_i=2.0, k=0.04, rel_thresh=0.01, nms_radius=1,
                  border=8, max_keypoints=None, kp_sigma=1.6):
    """Harris corner detector at one fixed scale.

    gray          2-D float image (any range; float32 in [0, 1] from io_utils.to_gray)
    sigma_d       derivative scale: the image is smoothed with this Gaussian before the gradients
    sigma_i       integration scale: the Gaussian window w that sums the gradient products
    k             Harris constant in R = det(M) - k * trace(M)^2  (0.04 - 0.06 in the lecture)
    rel_thresh    keep R > rel_thresh * max(R), so the threshold does not depend on image contrast
    nms_radius    non-maximum suppression over a (2r+1) x (2r+1) window
    border        ignore points closer than this to the image edge (descriptor window would leave the image)
    max_keypoints keep only the strongest N after suppression (None = all)
    kp_sigma      scale written into the key points: describe_sift sizes its window from it.
                  1.6 is the base blur of SIFT octave 0, so a Harris point is described like a
                  SIFT point at the finest scale. The scale is fixed: that is what E1a tests.

    Structure tensor at each pixel:  M = w * [[Ix^2, Ix Iy], [Ix Iy, Iy^2]]   (* = Gaussian window)
    Response:                        R = (A C - B^2) - k (A + C)^2,  A = w*Ix^2, B = w*IxIy, C = w*Iy^2
    """
    img = np.asarray(gray, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("detect_harris expects a single-channel image")
    ix, iy = gradients(gaussian_blur(img, sigma_d))
    a = gaussian_blur(ix * ix, sigma_i)
    b = gaussian_blur(ix * iy, sigma_i)
    c = gaussian_blur(iy * iy, sigma_i)
    r = (a * c - b * b) - k * (a + c) ** 2

    rmax = r.max()
    if rmax <= 0:
        return Keypoints.empty()
    cand = local_max_mask(r, nms_radius) & (r > rel_thresh * rmax)
    if border > 0:
        cand[:border, :] = cand[-border:, :] = False
        cand[:, :border] = cand[:, -border:] = False
    ys, xs = np.nonzero(cand)
    resp = r[ys, xs]
    order = np.argsort(-resp, kind="stable")
    if max_keypoints is not None:
        order = order[:max_keypoints]
    return Keypoints.from_arrays(xs[order], ys[order], sigma=kp_sigma, octave=0, layer=0.0,
                                 response=resp[order])


# ──────────────────────────────────────────────────────────────────────────────
# SIFT detector
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ScaleSpace:
    """Gaussian and DoG pyramids. Octave list index i is octave number first_octave + i
    (first_octave = -1 when the input was doubled). Each gauss[i] is (s + 3, h_i, w_i) and
    dog[i] is (s + 2, h_i, w_i); layer j of an octave has blur sigma0 * 2^(j / s) in that
    octave's pixels. describe_sift samples its windows from `gauss`."""
    gauss: list
    dog: list
    first_octave: int
    n_scales: int
    sigma0: float

    def octave_scale(self, octave):
        """Size of one pixel of `octave` in input-image pixels (0.5 for the doubled octave -1)."""
        return 2.0 ** octave


def _upsample2x(img):
    """Bilinear doubling with sample u = 2x landing exactly on input pixel x (size 2h-1 x 2w-1),
    so input coordinates are recovered as x = u / 2 without a half-pixel shift."""
    h, w = img.shape
    out = np.empty((2 * h - 1, 2 * w - 1), dtype=np.float64)
    out[::2, ::2] = img
    out[1::2, ::2] = 0.5 * (img[:-1] + img[1:])
    out[:, 1::2] = 0.5 * (out[:, :-1:2] + out[:, 2::2])
    return out


def build_scale_space(gray, cfg=LECTURE):
    """Gaussian scale space and differences of Gaussians (Section 2.2; Lowe 2004, Sec. 3)."""
    img = np.asarray(gray, dtype=np.float64)
    sigma_in, first = cfg.sigma_in, 0
    if cfg.upsample:
        img, sigma_in, first = _upsample2x(img), 2.0 * cfg.sigma_in, -1
    s = cfg.n_scales
    # blur to sigma0, taking into account the blur already in the image
    cur = gaussian_blur(img, np.sqrt(max(cfg.sigma0 ** 2 - sigma_in ** 2, 0.01)))

    if cfg.more_octaves:     # stop when the smallest side would drop below 16 px
        n_oct = int(np.floor(np.log2(min(img.shape) / 16.0))) + 1
    else:
        n_oct = cfg.n_octaves + (1 if cfg.upsample else 0)
    sig = [cfg.sigma0 * 2.0 ** (i / s) for i in range(s + 3)]
    inc = [0.0] + [np.sqrt(sig[i] ** 2 - sig[i - 1] ** 2) for i in range(1, s + 3)]

    gauss, dog = [], []
    for _ in range(n_oct):
        if min(cur.shape) < 2 * cfg.border + 3:
            break
        layers = [cur]
        for i in range(1, s + 3):                 # each layer blurs the previous one further
            layers.append(gaussian_blur(layers[-1], inc[i]))
        g = np.stack(layers).astype(np.float32)
        gauss.append(g)
        dog.append(g[1:] - g[:-1])
        cur = layers[s][::2, ::2]                 # blur 2*sigma0 here = sigma0 in the next octave
    return ScaleSpace(gauss=gauss, dog=dog, first_octave=first, n_scales=s, sigma0=cfg.sigma0)


def _extrema_26(d, thresh, border):
    """Layers 1..L-2 of one octave's DoG stack: points >= (or <=) all 26 neighbours and |D| > thresh."""
    L, h, w = d.shape
    if h <= 2 * border + 2 or w <= 2 * border + 2:
        return (np.zeros(0, int),) * 3
    b = max(border, 1)
    c = d[1:L - 1, b:h - b, b:w - b]
    is_max = np.abs(c) > thresh
    is_min = is_max.copy()
    is_max &= c > 0
    is_min &= c < 0
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                nb = d[1 + dz:L - 1 + dz, b + dy:h - b + dy, b + dx:w - b + dx]
                is_max &= c >= nb
                is_min &= c <= nb
    z, y, x = np.nonzero(is_max | is_min)
    return z + 1, y + b, x + b


def _derivatives(d, z, y, x):
    """Gradient (dx, dy, ds) and 3x3 Hessian of the DoG by central differences at integer points."""
    v = d[z, y, x].astype(np.float64)
    def at(dz, dy, dx):
        return d[z + dz, y + dy, x + dx].astype(np.float64)
    g = np.stack([(at(0, 0, 1) - at(0, 0, -1)) / 2,
                  (at(0, 1, 0) - at(0, -1, 0)) / 2,
                  (at(1, 0, 0) - at(-1, 0, 0)) / 2], axis=1)
    dxx = at(0, 0, 1) + at(0, 0, -1) - 2 * v
    dyy = at(0, 1, 0) + at(0, -1, 0) - 2 * v
    dss = at(1, 0, 0) + at(-1, 0, 0) - 2 * v
    dxy = (at(0, 1, 1) - at(0, 1, -1) - at(0, -1, 1) + at(0, -1, -1)) / 4
    dxs = (at(1, 0, 1) - at(1, 0, -1) - at(-1, 0, 1) + at(-1, 0, -1)) / 4
    dys = (at(1, 1, 0) - at(1, -1, 0) - at(-1, 1, 0) + at(-1, -1, 0)) / 4
    hess = np.stack([np.stack([dxx, dxy, dxs], 1),
                     np.stack([dxy, dyy, dys], 1),
                     np.stack([dxs, dys, dss], 1)], axis=1)
    return v, g, hess


def _refine_subpixel(d, z, y, x, border, max_iter=5):
    """Lowe 2004, Sec. 4: fit a 3-D quadratic, offset = -H^-1 g. When an offset component exceeds
    0.5 the extremum lies nearer another sample, so move there and refit (at most max_iter times).
    Returns integer positions, sub-sample offsets (x, y, s) and the interpolated value D(x_hat)."""
    L, h, w = d.shape
    border = max(border, 1)                    # the finite differences read one sample further out
    z, y, x = z.copy(), y.copy(), x.copy()
    keep = np.zeros(len(z), bool)
    off = np.zeros((len(z), 3))
    val = np.zeros(len(z))
    active = np.arange(len(z))
    for _ in range(max_iter):
        if len(active) == 0:
            break
        v, g, hess = _derivatives(d, z[active], y[active], x[active])
        det = np.linalg.det(hess)
        ok = np.abs(det) > 1e-12
        o = np.zeros((len(active), 3))
        o[ok] = -np.linalg.solve(hess[ok], g[ok][:, :, None])[:, :, 0]
        conv = ok & np.all(np.abs(o) < 0.5, axis=1)
        idx = active[conv]
        keep[idx] = True
        off[idx] = o[conv]
        val[idx] = v[conv] + 0.5 * np.sum(g[conv] * o[conv], axis=1)
        move = ok & ~conv
        a = active[move]
        x[a] += np.round(o[move, 0]).astype(int)
        y[a] += np.round(o[move, 1]).astype(int)
        z[a] += np.round(o[move, 2]).astype(int)
        inside = (z[a] >= 1) & (z[a] <= L - 2) & (y[a] >= border) & (y[a] < h - border) \
                 & (x[a] >= border) & (x[a] < w - border)
        active = a[inside]                     # not converged yet and still inside: iterate
    return keep, z, y, x, off, val


def _edge_mask(d, z, y, x, r):
    """Lowe 2004, Sec. 4.1: keep points with tr(H)^2 / det(H) < (r + 1)^2 / r for the 2x2 spatial
    Hessian; an edge has one large and one small principal curvature, so the ratio is large."""
    _, _, hess = _derivatives(d, z, y, x)
    dxx, dyy, dxy = hess[:, 0, 0], hess[:, 1, 1], hess[:, 0, 1]
    tr, det = dxx + dyy, dxx * dyy - dxy ** 2
    return (det > 0) & (tr ** 2 * r < (r + 1) ** 2 * det)


def detect_sift(gray, cfg=LECTURE, max_keypoints=None, return_scale_space=False):
    """SIFT key-point detector (Section 2.2): Gaussian scale space over >= 2 octaves, differences
    of Gaussians, 26-neighbour extrema above a contrast threshold. The E1b flags in `cfg` add
    upsampling, more octaves, sub-pixel refinement and the edge test; all off = lecture version.

    Returns Keypoints in input-image coordinates (and the ScaleSpace, for describe_sift, when
    return_scale_space=True). Orientation is assigned later, by describe_sift.
    """
    if not isinstance(cfg, SiftConfig):
        raise TypeError("cfg must be a SiftConfig")
    ss = build_scale_space(gray, cfg)
    s = cfg.n_scales
    parts = []
    for i, d in enumerate(ss.dog):
        # with refinement, Lowe tests the interpolated value: pre-select at half the threshold
        pre = 0.5 * cfg.contrast_thresh if cfg.subpixel else cfg.contrast_thresh
        z, y, x = _extrema_26(d, pre, cfg.border)
        if len(z) == 0:
            continue
        if cfg.subpixel:
            keep, z, y, x, off, val = _refine_subpixel(d, z, y, x, cfg.border)
            keep &= np.abs(val) > cfg.contrast_thresh
            z, y, x, off, val = z[keep], y[keep], x[keep], off[keep], val[keep]
        else:
            off = np.zeros((len(z), 3))
            val = d[z, y, x].astype(np.float64)
        if cfg.edge_filter and len(z):
            e = _edge_mask(d, z, y, x, cfg.edge_ratio)
            z, y, x, off, val = z[e], y[e], x[e], off[e], val[e]
        if len(z) == 0:
            continue
        octave = ss.first_octave + i
        f = ss.octave_scale(octave)
        layer = z + off[:, 2]
        parts.append(Keypoints.from_arrays(
            (x + off[:, 0]) * f, (y + off[:, 1]) * f,
            sigma=cfg.sigma0 * 2.0 ** (layer / s) * f,
            octave=octave, layer=layer, response=np.abs(val)))
    kps = Keypoints.concat(parts)
    order = np.argsort(-kps.response, kind="stable")
    if max_keypoints is not None:
        order = order[:max_keypoints]
    kps = kps.subset(order)
    return (kps, ss) if return_scale_space else kps
