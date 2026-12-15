"""
Step 5 — chaining: chain_homographies, and the canvas that holds every warped frame.

chain_homographies  pairwise H_{i -> i+1} -> H_{i -> ref} for every frame, ref = first / middle
compute_canvas      bounding box of all frames in the reference plane, area stretch of each frame,
                    and the canvas actually rendered (limited to --canvas-cap-mp megapixels)

Sign convention. A homography is defined up to scale, but the SIGN of its third row matters here:
w = h31 x + h32 y + h33 is positive for points in front of the reference camera and negative
behind it (more than 90 deg away). Dividing by h33 would flip the sign of the whole matrix
whenever h33 < 0, so products are rescaled only by their (positive) Frobenius norm.
"""
from dataclasses import dataclass, field

import numpy as np


def _unit(H):
    return H / np.linalg.norm(H)


def chain_homographies(pair_H, reference="middle"):
    """Bring every frame into the reference frame's coordinates (Section 2.2).

    pair_H     list of n-1 homographies, pair_H[i] maps frame i to frame i+1 (as estimated)
    reference  "first", "middle" (index (n-1)//2) or a frame index

    Built outward from the reference, one product per step:
        i < ref:  H_{i->ref} = H_{i+1->ref} @ H_{i->i+1}
        i > ref:  H_{i->ref} = H_{i-1->ref} @ inv(H_{i-1->i})
    With pair_H in the i -> i+1 direction, the frames after the reference need an inverse; the
    inverse of a 3x3 homography is well conditioned (cond is recorded in info), so the error that
    matters is the one accumulated over the products, not the inversion.

    Returns (H_to_ref, info): H_to_ref is a list of n 3x3 arrays (H_to_ref[ref] = I);
    info = {"reference": ref, "cond": [cond(H_{i->ref})], "hops": [|i - ref|]}.
    """
    n = len(pair_H) + 1
    if reference == "first":
        ref = 0
    elif reference == "middle":
        ref = (n - 1) // 2
    else:
        ref = int(reference)
    if not 0 <= ref < n:
        raise ValueError(f"reference frame {ref} outside 0..{n - 1}")
    P = [np.asarray(H, dtype=np.float64) for H in pair_H]
    out = [None] * n
    out[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):
        out[i] = _unit(out[i + 1] @ P[i])
    for i in range(ref + 1, n):
        out[i] = _unit(out[i - 1] @ np.linalg.inv(P[i - 1]))
    out[ref] = np.eye(3)
    info = {"reference": ref, "cond": [float(np.linalg.cond(H)) for H in out],
            "hops": [abs(i - ref) for i in range(n)]}
    return out, info


# ──────────────────────────────────────────────────────────────────────────────
# Canvas
# ──────────────────────────────────────────────────────────────────────────────

def _clip_halfplane(poly, a, b, c, eps):
    """Sutherland-Hodgman: the part of convex polygon `poly` (K, 2) where a x + b y + c >= eps."""
    out = []
    k = len(poly)
    for i in range(k):
        p, q = poly[i], poly[(i + 1) % k]
        fp, fq = a * p[0] + b * p[1] + c - eps, a * q[0] + b * q[1] + c - eps
        if fp >= 0:
            out.append(p)
        if (fp >= 0) != (fq >= 0):
            t = fp / (fp - fq)
            out.append(p + t * (q - p))
    return np.array(out).reshape(-1, 2)


def _shoelace(poly):
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _project(H, pts):
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


@dataclass
class Canvas:
    """Where the panorama is drawn. Canvas pixel = T @ reference-plane point.

    width, height    the rendered canvas (after the megapixel cap)
    full_bbox        (x0, y0, x1, y1) of every frame in the reference plane; inf when a frame
                     reaches past 90 deg from the reference (the planar panorama is unbounded)
    capped           True when the rendered canvas is a crop of full_bbox
    frames           per frame: area_stretch, visible_fraction, diverged, corners (reference plane)
    """
    T: np.ndarray
    width: int
    height: int
    full_bbox: tuple
    capped: bool
    frames: list = field(default_factory=list)

    def H_to_canvas(self, H_to_ref):
        return [self.T @ H for H in H_to_ref]

    def summary(self):
        x0, y0, x1, y1 = self.full_bbox
        return {"canvas_rendered": [self.width, self.height], "capped": self.capped,
                "canvas_full": [x1 - x0, y1 - y0], "frames": self.frames}


def compute_canvas(H_to_ref, sizes, ref=None, cap_mp=25.0, w_eps=1e-6):
    """Bounding box, per-frame area stretch (E8), and the canvas to render.

    H_to_ref  output of chain_homographies
    sizes     (width, height) of each frame
    ref       reference index (crop centre when the canvas is capped); default: where H = I
    cap_mp    largest canvas rendered, in megapixels. Sizes beyond it are still reported in
              full_bbox / frames; only the rendering is cropped around the reference frame.

    Each frame is the rectangle of its pixel edges, [-0.5, w-0.5] x [-0.5, h-0.5]. The part with
    w(x, y) > 0 lies in front of the reference camera. If all of it does, the frame maps to a
    convex quadrilateral whose area (shoelace) divided by w*h is the area stretch. If part of it
    does not, that part has no image on the reference plane: the frame is marked diverged, its
    stretch and the full canvas are infinite, and visible_fraction tells how much of it remains.
    """
    if ref is None:
        ref = int(np.argmin([np.linalg.norm(H / np.linalg.norm(H) - np.eye(3) / np.sqrt(3)) for H in H_to_ref]))
    frames, boxes, render_polys = [], [], []
    for i, (H, (w, h)) in enumerate(zip(H_to_ref, sizes)):
        H = np.asarray(H, dtype=np.float64)
        rect = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
        a, b, c = H[2]
        wv = rect @ H[2, :2] + c
        scale = np.abs(wv).max()
        visible = _clip_halfplane(rect, a, b, c, w_eps * scale)
        vis_frac = _shoelace(visible) / (w * h)
        diverged = bool(np.any(wv <= w_eps * scale))
        if not diverged:
            quad = _project(H, rect)
            area = _shoelace(quad)
            boxes.append((*quad.min(0), *quad.max(0)))
            render_polys.append(quad)
            frames.append({"frame": i, "area_stretch": area / (w * h), "visible_fraction": 1.0,
                           "diverged": False, "corners": quad.tolist()})
        else:
            # keep, for rendering only, the part at least 1% as close as the nearest corner:
            # beyond that the plane stretches by more than 10^4 and would fill any canvas
            part = _clip_halfplane(rect, a, b, c, 0.01 * scale)
            if len(part) >= 3:
                render_polys.append(_project(H, part))
            frames.append({"frame": i, "area_stretch": float("inf"), "visible_fraction": float(vis_frac),
                           "diverged": True, "corners": None})
    if any(f["diverged"] for f in frames):
        full = (-np.inf, -np.inf, np.inf, np.inf)
    else:
        bx = np.array(boxes)
        full = (bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max())

    pts = np.concatenate(render_polys)
    x0, y0 = np.floor(pts.min(0))
    x1, y1 = np.ceil(pts.max(0))
    W, Hh = int(x1 - x0) + 1, int(y1 - y0) + 1
    cap = cap_mp * 1e6
    capped = W * Hh > cap
    if capped:
        # crop around the reference frame's centre: shrink the longer side first, keep the canvas
        # inside the bounding box
        rw, rh = sizes[ref]
        cx, cy = _project(H_to_ref[ref], np.array([[(rw - 1) / 2, (rh - 1) / 2]]))[0]
        aspect = min(max(W / Hh, 1.0), 8.0)
        new_h = int(min(Hh, np.sqrt(cap / aspect)))
        new_w = int(min(W, cap // max(new_h, 1)))
        x0 = float(np.clip(np.floor(cx - new_w / 2), x0, x1 - new_w + 1))
        y0 = float(np.clip(np.floor(cy - new_h / 2), y0, y1 - new_h + 1))
        W, Hh = new_w, new_h
    T = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
    return Canvas(T=T, width=W, height=Hh, full_bbox=tuple(float(v) for v in full), capped=bool(capped),
                  frames=frames)
