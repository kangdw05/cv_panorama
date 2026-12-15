"""
Step 7 — blending: blend_images.

Frames are composited in order. Where the composite so far (I1) and the next frame (I2) overlap,
each row y gets its own overlap interval [x_l, x_r] and centre c = (x_l + x_r) / 2, and

    out = alpha * I1 + (1 - alpha) * I2,   alpha = clip(0.5 - s (x - c) / b, 0, 1)

where s = +1 when I1 lies to the left of I2 and -1 otherwise, so alpha falls linearly from 1 to 0
across a band of width b centred on the middle of the overlap (E6):
    band = 0        hard seam: each pixel from one frame only (alpha = 1 on I1's side of c)
    band = 10 / 50 / 200
    band = "whole"  b = x_r - x_l in every row: alpha goes from 1 at x_l to 0 at x_r (as in class)
A band wider than a row's overlap is narrowed to that overlap; otherwise alpha would still be
between 0 and 1 where the overlap ends and the panorama would jump there.

Per seam, numbers for E6 (gray levels, computed in the overlap only):
    seam_jump    mean over rows of | d out - (d I1 + d I2) / 2 | at the seam column, d = horizontal
                 central difference: the step the seam adds to what the two frames show there.
                 Absolute, so a structure cut by a misaligned seam counts as well as a brightness
                 step (0 = invisible seam).
    ghosting     mean of 4 alpha (1 - alpha) |I1 - g I2|, with g the exposure gain fitted on the
                 overlap (least squares): how much two DIFFERENT images are mixed. The gain is
                 removed first so that a brightness difference alone is not counted as ghosting
                 (0 for a hard seam; largest when misaligned frames are averaged over a wide band).
    gain         g above (exposure ratio of I1 to I2 in the overlap)
    mean_abs_diff  mean |I1 - I2| over the overlap: misalignment + exposure, whatever the band
"""
import numpy as np


def _gray(img):
    return img.mean(axis=2) if img.ndim == 3 else img


def blend_images(warped, canvas_size, band="whole"):
    """Composite warped frames (list of warp.Warped, in order) on a canvas of canvas_size = (w, h).

    Returns (panorama float32 (h, w, C), covered bool (h, w), info list with one dict per seam).
    """
    if band != "whole" and (not np.isscalar(band) or band < 0):
        raise ValueError('band must be a width in pixels (>= 0) or "whole"')
    cw, ch = canvas_size
    C = next((w.image.shape[2] for w in warped if w.image.size), 3)
    pano = np.zeros((ch, cw, C), np.float32)
    covered = np.zeros((ch, cw), bool)
    info = []
    for k, w in enumerate(warped):
        th, tw = w.filled.shape
        if th == 0 or tw == 0:
            continue
        sl = (slice(w.y0, w.y0 + th), slice(w.x0, w.x0 + tw))
        I1, M1 = pano[sl], covered[sl]          # views into the canvas
        I2, M2 = w.image, w.filled
        overlap = M1 & M2
        only2 = M2 & ~M1
        I1[only2] = I2[only2]                    # where only the new frame exists
        if overlap.any():
            alpha, stats = _alpha(overlap, M1, M2, band)
            a = alpha[..., None]
            mixed = a * I1 + (1.0 - a) * I2
            stats.update(_seam_stats(I1, I2, mixed, overlap, alpha, stats.pop("_centre")))
            I1[overlap] = mixed[overlap]
            stats["frame"] = k
            info.append(stats)
        M1 |= M2
    return pano, covered, info


def _alpha(overlap, M1, M2, band):
    """Weight of I1 at every overlap pixel of the tile (0 elsewhere), and per-seam statistics."""
    th, tw = overlap.shape
    xs = np.arange(tw, dtype=np.float64)[None, :]
    rows = overlap.any(axis=1)
    x_l = np.where(rows, overlap.argmax(axis=1), 0).astype(np.float64)
    x_r = np.where(rows, tw - 1 - overlap[:, ::-1].argmax(axis=1), 0).astype(np.float64)
    c = 0.5 * (x_l + x_r)

    # which side is I1 on? compare where the two frames extend beyond the overlap
    yy, xx = np.nonzero(M1 & ~M2)
    x1 = xx.mean() if len(xx) else 0.0
    yy, xx = np.nonzero(M2 & ~M1)
    x2 = xx.mean() if len(xx) else float(tw)
    s = 1.0 if x1 <= x2 else -1.0             # +1: I1 on the left, alpha falls to the right

    width = x_r - x_l                          # overlap width of each row (pixel centres)
    if band == "whole":
        b = np.maximum(width, 1e-9)
        alpha = np.clip(0.5 - s * (xs - c[:, None]) / b[:, None], 0.0, 1.0)
        b_used = width
    elif band == 0:
        alpha = np.where(s * (xs - c[:, None]) <= 0, 1.0, 0.0)
        b_used = np.zeros_like(width)
    else:
        b_used = np.minimum(float(band), width)
        b = np.maximum(b_used, 1e-9)
        alpha = np.clip(0.5 - s * (xs - c[:, None]) / b[:, None], 0.0, 1.0)
        alpha = np.where(b_used[:, None] < 1e-6, np.where(s * (xs - c[:, None]) <= 0, 1.0, 0.0), alpha)
    alpha = np.where(overlap, alpha, 0.0)
    stats = {"overlap_px": int(overlap.sum()), "rows": int(rows.sum()),
             "overlap_width_median": float(np.median(width[rows])) if rows.any() else 0.0,
             "band_used_median": float(np.median(b_used[rows])) if rows.any() else 0.0,
             "i1_side": "left" if s > 0 else "right",
             "_centre": np.where(rows, c, np.nan)}
    return alpha, stats


def _seam_stats(I1, I2, out, overlap, alpha, centre):
    g1, g2, go = _gray(I1), _gray(I2), _gray(out)
    diff = np.abs(g1 - g2)
    a, b = g1[overlap], g2[overlap]
    gain = float(np.dot(a, b) / max(np.dot(b, b), 1e-12))       # I1 ~ gain * I2
    ghost = (4.0 * alpha * (1.0 - alpha) * np.abs(g1 - gain * g2))[overlap].mean()
    # horizontal gradient at the seam column of each row (central difference)
    ys = np.nonzero(np.isfinite(centre))[0]
    cx = np.round(centre[ys]).astype(int)
    ok = (cx >= 1) & (cx <= overlap.shape[1] - 2)
    ys, cx = ys[ok], cx[ok]
    ok = overlap[ys, cx - 1] & overlap[ys, cx + 1]
    ys, cx = ys[ok], cx[ok]
    if len(ys):
        def dx(g):
            return (g[ys, cx + 1] - g[ys, cx - 1]) / 2.0
        jump = float(np.mean(np.abs(dx(go) - 0.5 * (dx(g1) + dx(g2)))))
    else:
        jump = float("nan")
    return {"seam_jump": jump, "ghosting": float(ghost), "gain": gain,
            "mean_abs_diff": float(diff[overlap].mean())}
