"""
Step 2 — description: describe_sift.

Lecture version (Section 2.2), all flags off:
  1. orientation: 36-bin histogram (10 deg per bin) of gradient directions in the 16x16 window
     around the key point, each sample weighted by its gradient magnitude; the key point takes
     the centre of the highest bin.
  2. a 16x16 window turned to that orientation and sampled by bilinear interpolation from the
     Gaussian image of the key point's octave and layer (one sample per octave pixel).
  3. 4x4 cells of 4x4 samples; in each, an 8-bin histogram (45 deg per bin) of the gradient
     direction relative to the key point's orientation, weighted by magnitude -> 128 numbers.
  4. normalised to unit length (L2).

E1b flags (pipeline/config.py) replace parts of this one at a time:
  orient_interp  Gaussian weight (sigma = 1.5 x scale) over a radius of 3 x 1.5 x scale, and a
                 parabola through the highest bin and its neighbours  (Lowe 2004, Sec. 5)
  multi_orient   one key point per histogram peak within 80% of the highest  (Lowe 2004, Sec. 5)
  desc_interp    window scaled with the key point (cell width 3 x scale), Gaussian weight over the
                 window, trilinear spreading over neighbouring cells and bins  (Lowe 2004, Sec. 6.1)
  norm="clip"    clip entries at 0.2 and normalise again  (Lowe 2004, Sec. 6.1)
  norm="root"    RootSIFT: L1-normalise, then square root  (Arandjelovic & Zisserman, CVPR 2012)
"""
import numpy as np

from .config import LECTURE
from .detect import build_scale_space
from .filters import bilinear_sample, gradients
from .keypoints import Keypoints

N_ORI_BINS = 36
TWO_PI = 2.0 * np.pi


def describe_sift(gray, kps, cfg=LECTURE, scale_space=None):
    """SIFT descriptors for key points from detect_harris or detect_sift.

    gray         the image the key points were detected in
    kps          Keypoints (input-image coordinates)
    cfg          SiftConfig: the descriptor flags select the E1b version
    scale_space  the ScaleSpace from detect_sift(..., return_scale_space=True), to avoid building
                 it twice; built here when None (always the case for Harris points)

    Returns (kps_out, desc): kps_out carries the assigned `angle` (radians, image axes with y
    down). With multi_orient one input point can appear more than once; points whose window has
    no gradient at all are dropped. desc is (len(kps_out), 128) float32.
    """
    if len(kps) == 0:
        return Keypoints.empty(), np.zeros((0, 128), np.float32)
    ss = scale_space if scale_space is not None else build_scale_space(gray, cfg)
    n_layers = ss.gauss[0].shape[0]
    oi = kps.octave - ss.first_octave                     # index into ss.gauss
    if np.any(oi < 0) or np.any(oi >= len(ss.gauss)):
        raise ValueError("key points come from octaves this scale space does not have "
                         "(pass the same SiftConfig used for detection)")
    li = np.clip(np.round(kps.layer).astype(int), 0, n_layers - 1)

    out_idx, out_ang, out_desc = [], [], []
    for o, l in sorted(set(zip(oi.tolist(), li.tolist()))):
        sel = np.nonzero((oi == o) & (li == l))[0]
        gx, gy = gradients(ss.gauss[o][l].astype(np.float64))
        f = ss.octave_scale(ss.first_octave + o)          # octave pixel size in input pixels
        xo, yo, so = kps.x[sel] / f, kps.y[sel] / f, kps.sigma[sel] / f
        rep, theta = _orientations(gx, gy, xo, yo, so, cfg)
        d = _descriptor(gx, gy, xo[rep], yo[rep], so[rep], theta, cfg)
        out_idx.append(sel[rep])
        out_ang.append(theta)
        out_desc.append(d)

    idx = np.concatenate(out_idx)
    ang = np.concatenate(out_ang)
    desc = np.concatenate(out_desc)
    desc, ok = _normalise(desc, cfg.norm)
    kps_out = kps.subset(idx[ok])
    kps_out.angle = ang[ok]
    return kps_out, desc[ok].astype(np.float32)


def _gradient_at(gx, gy, x, y):
    """Gradient magnitude and direction (0..2pi) at real-valued points; invalid outside the image."""
    vx, valid = bilinear_sample(gx, x, y)
    vy, _ = bilinear_sample(gy, x, y)
    mag = np.hypot(vx, vy) * valid
    ang = np.mod(np.arctan2(vy, vx), TWO_PI)
    return mag, ang


def _orientations(gx, gy, xo, yo, so, cfg):
    """Dominant orientation(s). Returns (rep, theta): key point index for each orientation found."""
    n = len(xo)
    if cfg.orient_interp:
        sig = 1.5 * so                                       # Gaussian weight, Lowe Sec. 5
        r_max = int(np.ceil(3.0 * sig.max()))
        t = np.arange(-r_max, r_max + 1, dtype=np.float64)
        du, dv = np.meshgrid(t, t)
        du, dv = du.ravel()[None], dv.ravel()[None]          # (1, M)
        d2 = du ** 2 + dv ** 2
        w = np.exp(-d2 / (2.0 * sig[:, None] ** 2)) * (d2 <= (3.0 * sig[:, None]) ** 2)
    else:
        t = np.arange(16, dtype=np.float64) - 7.5            # the 16x16 window, unweighted
        du, dv = np.meshgrid(t, t)
        du, dv = du.ravel()[None], dv.ravel()[None]
        w = np.ones((n, du.shape[1]))
    mag, ang = _gradient_at(gx, gy, xo[:, None] + du, yo[:, None] + dv)
    bins = np.floor(ang / TWO_PI * N_ORI_BINS).astype(int) % N_ORI_BINS
    flat = np.arange(n)[:, None] * N_ORI_BINS + bins
    hist = np.bincount(flat.ravel(), weights=(mag * w).ravel(), minlength=n * N_ORI_BINS)
    hist = hist.reshape(n, N_ORI_BINS)

    left, right = np.roll(hist, 1, axis=1), np.roll(hist, -1, axis=1)
    hmax = hist.max(axis=1, keepdims=True)
    if cfg.multi_orient:
        peak = (hist > left) & (hist > right) & (hist >= 0.8 * hmax) & (hmax > 0)
    else:
        peak = np.zeros_like(hist, dtype=bool)
        peak[np.arange(n), hist.argmax(axis=1)] = True
    rep, b = np.nonzero(peak)
    if cfg.orient_interp:                                    # vertex of the parabola through 3 bins
        hl, hc, hr = left[rep, b], hist[rep, b], right[rep, b]
        den = hl - 2.0 * hc + hr
        off = np.where(np.abs(den) > 1e-12, 0.5 * (hl - hr) / np.where(den == 0, 1, den), 0.0)
    else:
        off = np.zeros(len(rep))
    theta = np.mod((b + 0.5 + off) * TWO_PI / N_ORI_BINS, TWO_PI)
    return rep, theta


def _descriptor(gx, gy, xo, yo, so, theta, cfg):
    """Unnormalised 4x4x8 histograms from a 16x16 window turned by theta. Returns (n, 128)."""
    n = len(xo)
    i = np.arange(16, dtype=np.float64)
    ii, jj = np.meshgrid(i, i)                               # ii: column (x), jj: row (y)
    ii, jj = ii.ravel()[None], jj.ravel()[None]              # (1, 256)
    spacing = (0.75 * so)[:, None] if cfg.desc_interp else 1.0   # 4 samples per cell of 3 x scale
    u, v = (ii - 7.5) * spacing, (jj - 7.5) * spacing
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    x = xo[:, None] + c * u - s * v
    y = yo[:, None] + s * u + c * v
    mag, ang = _gradient_at(gx, gy, x, y)
    rel = np.mod(ang - theta[:, None], TWO_PI)               # direction relative to the key point
    base = np.arange(n)[:, None] * 128

    if not cfg.desc_interp:                                  # lecture: hard binning
        cell = (jj // 4) * 4 + (ii // 4)
        ob = np.floor(rel / (TWO_PI / 8)).astype(int) % 8
        flat = base + (cell * 8 + ob).astype(int)
        return np.bincount(flat.ravel(), weights=mag.ravel(), minlength=n * 128).reshape(n, 128)

    # Lowe Sec. 6.1: Gaussian weight with sigma = half the window, then trilinear interpolation:
    # each sample is shared by the 2 nearest cells in x, in y, and the 2 nearest orientation bins.
    wgt = mag * np.exp(-((ii - 7.5) ** 2 + (jj - 7.5) ** 2) / (2.0 * 8.0 ** 2))
    cx = (ii + 0.5) / 4.0 - 0.5                              # cell coordinate, cell centres at 0..3
    cy = (jj + 0.5) / 4.0 - 0.5
    co = rel / (TWO_PI / 8)                                  # bin coordinate, bin centres at 0..7
    x0, y0, o0 = np.floor(cx), np.floor(cy), np.floor(co)
    fx, fy, fo = cx - x0, cy - y0, co - o0
    out = np.zeros(n * 128)
    for dx, wx in ((0, 1 - fx), (1, fx)):
        xi = x0 + dx
        for dy, wy in ((0, 1 - fy), (1, fy)):
            yi = y0 + dy
            inside = (xi >= 0) & (xi <= 3) & (yi >= 0) & (yi <= 3)
            for do, wo in ((0, 1 - fo), (1, fo)):
                oi = (o0 + do) % 8
                flat = base + ((np.clip(yi, 0, 3) * 4 + np.clip(xi, 0, 3)) * 8 + oi).astype(int)
                wts = wgt * wx * wy * wo * inside
                out += np.bincount(flat.ravel(), weights=wts.ravel(), minlength=n * 128)
    return out.reshape(n, 128)


def _normalise(desc, norm):
    """Returns (normalised descriptors, mask of rows that were not all zero)."""
    ok = desc.sum(axis=1) > 0
    d = desc.copy()
    if norm == "root":
        d /= np.maximum(d.sum(axis=1, keepdims=True), 1e-12)
        return np.sqrt(d), ok
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    if norm == "clip":
        d = np.minimum(d, 0.2)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    elif norm != "l2":
        raise ValueError(f"unknown norm '{norm}' (l2, clip or root)")
    return d, ok
