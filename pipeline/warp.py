"""
Step 6 — warping: warp_image.

Inverse warping (default, Section 2.2): for every canvas pixel, map back into the frame with
H^-1 and interpolate there, so every canvas pixel inside the frame's footprint gets a value.
Forward warping (E5): push every frame pixel through H; canvas pixels that no frame pixel lands
on stay empty. These are the "holes" E5 counts.

Hole definition (E5): a canvas pixel inside the frame's footprint (its back-projection falls
inside the frame's pixel area and in front of the camera) that received no value.

The result covers only the frame's bounding box on the canvas (a tile with its offset), so a
large canvas never has to be held once per frame.
"""
from dataclasses import dataclass

import numpy as np

from .chain import _clip_halfplane


@dataclass
class Warped:
    """One frame on the canvas, restricted to the tile [y0:y0+h, x0:x0+w] of the canvas."""
    image: np.ndarray       # (h, w, C) float32, values where `filled`, 0 elsewhere
    filled: np.ndarray      # (h, w) bool: pixel received a value
    footprint: np.ndarray   # (h, w) bool: pixel lies inside the frame's footprint
    x0: int
    y0: int

    @property
    def holes(self):
        return int(np.count_nonzero(self.footprint & ~self.filled))

    @property
    def footprint_px(self):
        return int(np.count_nonzero(self.footprint))


def _tile_box(H, src_w, src_h, canvas_w, canvas_h):
    """Canvas bounding box of the frame's visible part, clipped to the canvas; None if empty."""
    rect = np.array([[-0.5, -0.5], [src_w - 0.5, -0.5], [src_w - 0.5, src_h - 0.5], [-0.5, src_h - 0.5]])
    a, b, c = H[2]
    scale = np.abs(rect @ H[2, :2] + c).max()
    part = _clip_halfplane(rect, a, b, c, 1e-6 * scale)
    if len(part) < 3:
        return None
    q = np.c_[part, np.ones(len(part))] @ H.T
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        p = q[:, :2] / q[:, 2:3]
    p = np.nan_to_num(p, nan=0.0, posinf=1e12, neginf=-1e12)
    x0 = int(max(0, np.floor(p[:, 0].min())))
    y0 = int(max(0, np.floor(p[:, 1].min())))
    x1 = int(min(canvas_w - 1, np.ceil(p[:, 0].max())))
    y1 = int(min(canvas_h - 1, np.ceil(p[:, 1].max())))
    if x1 < x0 or y1 < y0:
        return None
    return x0, y0, x1, y1


def _sample(img, x, y, interp):
    """img (h, w, C) at real points (x, y), with edge replication. Returns (..., C)."""
    h, w = img.shape[:2]
    if interp == "nearest":
        xi = np.clip(np.rint(x).astype(np.int64), 0, w - 1)
        yi = np.clip(np.rint(y).astype(np.int64), 0, h - 1)
        return img[yi, xi]
    xc, yc = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    x0 = np.minimum(np.floor(xc).astype(np.int64), max(w - 2, 0))
    y0 = np.minimum(np.floor(yc).astype(np.int64), max(h - 2, 0))
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (xc - x0)[..., None], (yc - y0)[..., None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)


def _footprint(Hinv, xs, ys, src_w, src_h):
    """Back-project canvas pixels; inside the frame's pixel area and in front of the camera.
    q = H^-1 (u, v, 1); the frame point maps forward with third coordinate 1 / q3, so q3 > 0 is
    required, otherwise (u, v) is the image of a point behind the camera."""
    q0 = Hinv[0, 0] * xs + Hinv[0, 1] * ys + Hinv[0, 2]
    q1 = Hinv[1, 0] * xs + Hinv[1, 1] * ys + Hinv[1, 2]
    q2 = Hinv[2, 0] * xs + Hinv[2, 1] * ys + Hinv[2, 2]
    front = q2 > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        sx, sy = q0 / q2, q1 / q2
    inside = front & (sx >= -0.5) & (sx <= src_w - 0.5) & (sy >= -0.5) & (sy <= src_h - 0.5)
    return inside, np.where(inside, sx, 0.0), np.where(inside, sy, 0.0)


def warp_image(img, H, canvas_size, method="inverse", interp="bilinear", chunk_rows=256):
    """Warp one frame onto the canvas.

    img          (h, w) or (h, w, C) frame (uint8 or float)
    H            3x3, frame -> canvas (Canvas.H_to_canvas), positive scale (see chain.py)
    canvas_size  (width, height) of the canvas
    method       "inverse" (Section 2.2 default) or "forward" (E5)
    interp       "bilinear" (default) or "nearest" (E5). For forward warping, bilinear means
                 splatting: each frame pixel spreads over the 4 canvas pixels around where it
                 lands, with bilinear weights, and each canvas pixel takes the weighted mean.

    Returns a Warped tile (image, filled, footprint, x0, y0); Warped.holes counts the holes.
    """
    if method not in ("inverse", "forward") or interp not in ("bilinear", "nearest"):
        raise ValueError("method: inverse | forward; interp: bilinear | nearest")
    src = np.asarray(img, dtype=np.float32)
    if src.ndim == 2:
        src = src[:, :, None]
    sh, sw, C = src.shape
    H = np.asarray(H, dtype=np.float64)
    cw, ch = canvas_size
    box = _tile_box(H, sw, sh, cw, ch)
    if box is None:
        z = np.zeros((0, 0), bool)
        return Warped(np.zeros((0, 0, C), np.float32), z, z, 0, 0)
    x0, y0, x1, y1 = box
    tw, th = x1 - x0 + 1, y1 - y0 + 1
    Hinv = np.linalg.inv(H)

    footprint = np.zeros((th, tw), bool)
    out = np.zeros((th, tw, C), np.float32)
    filled = np.zeros((th, tw), bool)
    xs_row = np.arange(x0, x1 + 1, dtype=np.float64)
    for r in range(0, th, chunk_rows):                    # rows in blocks: bounded memory
        ys = np.arange(y0 + r, y0 + min(r + chunk_rows, th), dtype=np.float64)
        X, Y = np.meshgrid(xs_row, ys)
        inside, sx, sy = _footprint(Hinv, X, Y, sw, sh)
        footprint[r:r + len(ys)] = inside
        if method == "inverse":
            vals = _sample(src, sx[inside], sy[inside], interp)
            blk = out[r:r + len(ys)]
            blk[inside] = vals
            filled[r:r + len(ys)] = inside

    if method == "forward":
        yy, xx = np.mgrid[0:sh, 0:sw]
        xx, yy = xx.ravel().astype(np.float64), yy.ravel().astype(np.float64)
        q = H @ np.vstack([xx, yy, np.ones_like(xx)])
        ok = q[2] > 0
        u = q[0, ok] / q[2, ok] - x0
        v = q[1, ok] / q[2, ok] - y0
        vals = src.reshape(-1, C)[ok]
        acc = np.zeros((th * tw, C))
        wsum = np.zeros(th * tw)
        if interp == "nearest":
            ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
            targets = [(ui, vi, np.ones(len(u)))]
        else:
            uf, vf = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
            fu, fv = u - uf, v - vf
            targets = [(uf, vf, (1 - fu) * (1 - fv)), (uf + 1, vf, fu * (1 - fv)),
                       (uf, vf + 1, (1 - fu) * fv), (uf + 1, vf + 1, fu * fv)]
        for ti, tj, wt in targets:
            m = (ti >= 0) & (ti < tw) & (tj >= 0) & (tj < th) & (wt > 0)
            flat = tj[m] * tw + ti[m]
            wsum += np.bincount(flat, weights=wt[m], minlength=th * tw)
            for k in range(C):
                acc[:, k] += np.bincount(flat, weights=wt[m] * vals[m, k], minlength=th * tw)
        has = wsum > 1e-12
        out = np.zeros((th * tw, C), np.float32)
        out[has] = (acc[has] / wsum[has, None]).astype(np.float32)
        out = out.reshape(th, tw, C)
        filled = has.reshape(th, tw) & footprint      # splats just outside the footprint are dropped
        out[~filled] = 0

    if img.ndim == 2:
        out = out[:, :, :1]
    return Warped(image=out, filled=filled, footprint=footprint, x0=x0, y0=y0)
