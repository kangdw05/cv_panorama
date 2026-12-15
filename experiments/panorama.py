"""
Final panoramas (Section 3 deliverable): `python main.py --panorama`

Runs the whole pipeline once per set with the pipeline defaults (README) — SIFT features, ratio
test, RANSAC + refit with normalized DLT, chaining to the reference frame, inverse warping with
bilinear interpolation, linear alpha blending over --band — and saves the panorama.

Set 2 is expected to fail (Section 4). A step that raises is recorded in summary.json with the
step it stopped at and the panorama is skipped; a panorama that is built but ghosted is still
saved, because how it fails is what E9 analyses.

Outputs (results/panorama/):
    set1_panorama.jpg, set2_panorama.jpg   full-resolution panoramas (black = no frame covers it)
    figs/set{1,2}_outlines.png             the panorama with each frame's outline and index
    summary.json                           per set: frames, pairs (matches, inliers), reference,
                                           canvas, area stretch, seams, H_to_ref, time per step
    pairs.csv                              one row per (set, pair)
"""
import time

import numpy as np
import cv2
from matplotlib import patheffects

from pipeline import warp_image, blend_images, chain_homographies, compute_canvas
from pipeline.io_utils import ResultWriter, load_frame_set
from . import plotstyle as ps
from .common import config_of, pair_homographies, to_u8


def _build(args, fs):
    """One panorama; returns (result dict, panorama uint8 or None, canvas or None)."""
    res = {"frames": len(fs), "frame_size": list(fs.sizes[0]), "status": "ok", "stopped_at": None}
    t = {}

    def step(name, fn):
        t0 = time.perf_counter()
        try:
            return fn()
        finally:
            t[name] = round(time.perf_counter() - t0, 2)

    try:
        pair_H, pairs = step("features + matching + homography", lambda: pair_homographies(args, fs))
        res["pairs"] = pairs
        H_to_ref, chain = step("chaining", lambda: chain_homographies(pair_H, args.reference))
        ref = chain["reference"]
        cv = step("canvas", lambda: compute_canvas(H_to_ref, fs.sizes, ref=ref, cap_mp=args.canvas_cap_mp))
        res.update(reference=ref, H_to_ref=[H.tolist() for H in H_to_ref], canvas=cv.summary())
        size = (cv.width, cv.height)
        Hc = cv.H_to_canvas(H_to_ref)
        warped = step("warping", lambda: [warp_image(fs.load(i), Hc[i], size) for i in range(len(fs))])
        pano, covered, seams = step("blending", lambda: blend_images(warped, size, band=args.band))
    except Exception as e:                       # Set 2 may stop anywhere: record where
        res.update(status="failed", stopped_at=f"{type(e).__name__}: {e}", time_s=t)
        return res, None, None
    res.update(seams=seams, covered_fraction=float(covered.mean()), time_s=t)
    if cv.capped:
        res["status"] = "capped"
    if any(f["diverged"] for f in cv.frames):
        res["status"] = "diverged"
    return res, to_u8(pano), cv


def _outlines(w, label, pano, cv):
    """The panorama with each frame's outline (thin white) and its index at the centre."""
    h, wd = pano.shape[:2]
    fig, ax = ps.figure(10, 10 * h / wd + 0.5)
    ax.imshow(cv2.cvtColor(pano, cv2.COLOR_BGR2RGB), interpolation="antialiased")
    for f in cv.frames:
        if f["corners"] is None:
            continue
        q = np.asarray(f["corners"], float)
        q = np.c_[q, np.ones(4)] @ cv.T.T
        q = q[:, :2] / q[:, 2:]
        ax.plot(*np.vstack([q, q[:1]]).T, color="white", linewidth=0.6, alpha=0.8)
        cx, cy = q.mean(0)
        if 0 <= cx < wd and 0 <= cy < h:
            ax.text(cx, cy, str(f["frame"]), color="white", fontsize=7, ha="center", va="center",
                    path_effects=[patheffects.withStroke(linewidth=2, foreground="black")])
    ax.set_xlim(0, wd)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(f"{label}: {len(cv.frames)} frames, canvas {cv.width} x {cv.height}", fontsize=9)
    w.save_figure(fig, f"{label}_outlines")


def run(args):
    w = ResultWriter(args.out, "panorama", config_of(args, band=args.band, sets=args.sets))
    summary, rows = {}, []
    for s in args.sets:
        label = f"set{s}"
        folder = args.set1 if s == 1 else args.set2
        try:
            fs = load_frame_set(folder)
        except (FileNotFoundError, ValueError) as e:
            print(f"  {label}: {e}")
            summary[label] = {"status": "missing", "stopped_at": str(e)}
            continue
        print(f"  {label}: {folder}, {len(fs)} frames")
        res, pano, cv = _build(args, fs)
        res["folder"] = folder
        summary[label] = res
        for p in res.get("pairs", []):
            rows.append({"set": label, **p})
        if pano is None:
            print(f"    stopped: {res['stopped_at']}")
            continue
        w.save_image(f"{label}_panorama.jpg", pano)
        _outlines(w, label, pano, cv)
        ghost = [x["ghosting"] for x in res["seams"]]
        print(f"    {res['status']}: canvas {cv.width} x {cv.height} (reference frame {res['reference']}), "
              f"inliers per pair {min(p['n_inliers'] for p in res['pairs'])}-"
              f"{max(p['n_inliers'] for p in res['pairs'])}, "
              f"ghosting mean {np.mean(ghost) if ghost else float('nan'):.2f}, "
              f"{sum(res['time_s'].values()):.0f} s")
    w.save_csv("pairs.csv", rows)
    w.save_json("summary.json", {"note": "status reports only whether the pipeline ran to the end; whether a "
                                         "panorama is usable is judged by E9 (ghosting vs Set 1). time_s of "
                                         "the feature step is short when features come from the cache.",
                                 **summary})
    print(f"  -> {w.dir}")
    return summary
