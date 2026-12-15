"""
E5 Warping: forward vs. inverse, nearest vs. bilinear — number of holes.

Every Set 1 frame is warped onto the same canvas (pipeline defaults: middle reference, refit
homographies) by each of the four combinations. A hole is a canvas pixel inside a frame's
footprint (it back-projects into the frame, w > 0) that received no value. Holes are counted per
frame, next to the frame's area stretch (forward warping leaves gaps where the frame is
magnified), and again in the panorama after blending, where an overlapping frame may fill them.

Forward + bilinear is splatting: each frame pixel spreads over the 4 canvas pixels around where it
lands (pipeline/warp.py).

--cross-check compares inverse + bilinear with cv2.warpPerspective on the most stretched frame
(debugging only).

Outputs (results/E5/): metrics.csv (frame x method), table_summary.csv, summary.json, figs/.
"""
import time

import numpy as np
import cv2

from pipeline import warp_image, blend_images
from . import plotstyle as ps
from .common import start, build_canvas, paste

COMBOS = [("inverse", "bilinear"), ("inverse", "nearest"), ("forward", "bilinear"), ("forward", "nearest")]
HOLE = np.array([48, 114, 244], np.uint8)        # BGR of #f47230 (orange)
OUTSIDE = np.array([232, 232, 232], np.uint8)


def _label(m, i):
    return f"{m} + {i}"


def run(args):
    w, fs, _ = start(args, "E5", varies="warping: forward/inverse x nearest/bilinear")
    st = build_canvas(args, fs)
    cv = st["canvas"]
    size = (cv.width, cv.height)
    frames = [fs.load(i) for i in range(len(fs))]
    print(f"  canvas {cv.width} x {cv.height}, reference frame {st['chain']['reference']}")

    tiles = {}
    pano_holes = {}
    for method, interp in COMBOS:
        lab = _label(method, interp)
        warped = []
        for i, img in enumerate(frames):
            t0 = time.perf_counter()
            wp = warp_image(img, st["H_canvas"][i], size, method=method, interp=interp)
            dt = time.perf_counter() - t0
            fr = cv.frames[i]
            w.add_row(method=method, interp=interp, frame=i, area_stretch=fr["area_stretch"],
                      footprint_px=wp.footprint_px, holes=wp.holes,
                      hole_fraction=wp.holes / max(wp.footprint_px, 1), seconds=dt)
            warped.append(wp)
        _, covered, _ = blend_images(warped, size, band="whole")
        union = np.zeros((cv.height, cv.width), bool)
        for wp in warped:
            union |= paste(wp.footprint, wp.x0, wp.y0, size)
        pano_holes[lab] = {"holes": int((union & ~covered).sum()), "footprint_px": int(union.sum())}
        tiles[lab] = warped
    w.save_metrics()

    # ── summary ──
    table = []
    for method, interp in COMBOS:
        lab = _label(method, interp)
        rs = [r for r in w.rows if r["method"] == method and r["interp"] == interp]
        table.append({"method": method, "interp": interp,
                      "holes_total": int(sum(r["holes"] for r in rs)),
                      "hole_fraction_mean": float(np.mean([r["hole_fraction"] for r in rs])),
                      "hole_fraction_max": float(np.max([r["hole_fraction"] for r in rs])),
                      "panorama_holes": pano_holes[lab]["holes"],
                      "panorama_hole_fraction": pano_holes[lab]["holes"] / max(pano_holes[lab]["footprint_px"], 1),
                      "seconds_total": float(sum(r["seconds"] for r in rs))})
    extra = {}
    if args.cross_check:      # debugging only: OpenCV's inverse warping on the most stretched frame
        # (not the reference frame: its H is a whole-pixel shift, which any method copies exactly)
        r = int(np.argmax([f["area_stretch"] if np.isfinite(f["area_stretch"]) else -1 for f in cv.frames]))
        extra["cv2_cross_check_frame"] = r
        wp = tiles[_label("inverse", "bilinear")][r]
        th, tw = wp.filled.shape
        T = np.array([[1, 0, -wp.x0], [0, 1, -wp.y0], [0, 0, 1]], float) @ st["H_canvas"][r]
        ref = cv2.warpPerspective(frames[r], T, (tw, th), flags=cv2.INTER_LINEAR).astype(np.float32)
        m = wp.filled.copy()
        m[:1] = m[-1:] = False
        m[:, :1] = m[:, -1:] = False
        extra["cv2_inverse_bilinear_mean_abs_diff"] = float(np.abs(ref[m] - wp.image[m]).mean())
    w.save_csv("table_summary.csv", table)
    w.save_json("summary.json", {"canvas": [cv.width, cv.height], "reference": st["chain"]["reference"],
                                 "pairs": st["pairs"], "table": table,
                                 "area_stretch": [f["area_stretch"] for f in cv.frames], **extra})

    _figures(w, cv, tiles, len(frames), st["chain"]["reference"])

    for t in table:
        print(f"  {t['method']:7s} + {t['interp']:8s}: holes {t['holes_total']:9d} (mean {t['hole_fraction_mean']:6.1%}, "
              f"max {t['hole_fraction_max']:6.1%}), in the panorama {t['panorama_holes']:8d}, {t['seconds_total']:.1f} s")
    if extra:
        print(f"  cross-check: |ours - cv2.warpPerspective| = {extra['cv2_inverse_bilinear_mean_abs_diff']:.3f} (0..255)")
    print(f"  -> {w.dir}")


def _figures(w, cv, tiles, n, ref):
    # 1. hole fraction per frame, one series per combination, with the frame's area stretch
    fig, ax = ps.figure(8, 3.4)
    x = np.arange(n)
    for k, (method, interp) in enumerate(COMBOS):
        v = [100 * r["hole_fraction"] for r in w.rows if r["method"] == method and r["interp"] == interp]
        ax.bar(x + (k - 1.5) * 0.2, v, 0.19, color=ps.SERIES[k], label=_label(method, interp))
        for xx, vv in zip(x + (k - 1.5) * 0.2, v):      # a zero bar is invisible: say "0"
            if vv == 0:
                ax.annotate("0", (xx, 0), xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom", fontsize=7, color=ps.TEXT2)
    ax.set_xticks(x, [f"frame {i}\nstretch {cv.frames[i]['area_stretch']:.2f}" + (" (ref)" if i == ref else "")
                      for i in range(n)], fontsize=8)
    ax.set_ylabel("holes (% of the frame's footprint)")
    ax.set_title("E5: holes per warped frame")
    ax.legend(fontsize=8, ncol=2)
    w.save_figure(fig, "e5_holes_per_frame")

    # 2. the same crop of the most stretched frame, warped four ways; holes in orange
    k = int(np.argmax([f["area_stretch"] if np.isfinite(f["area_stretch"]) else -1 for f in cv.frames]))
    base = tiles[_label("inverse", "bilinear")][k]
    ys, xs = np.nonzero(base.footprint)
    ref_tile = tiles[_label("inverse", "bilinear")][ref]
    ref_cx = ref_tile.x0 + ref_tile.filled.shape[1] / 2
    far = xs.max() if base.x0 + xs.mean() > ref_cx else xs.min()           # outer edge, most stretched
    cw, chh = 260, 170
    cx = int(np.clip(far - np.sign(far - xs.mean()) * (cw * 0.7), cw // 2, base.footprint.shape[1] - cw // 2))
    col = base.footprint[:, int(np.clip(cx, 0, base.footprint.shape[1] - 1))]
    cy = int(np.median(np.nonzero(col)[0])) if col.any() else int(ys.mean())
    fig, axes = ps.figure(9, 5.4, ncols=2, nrows=2)
    for a, (method, interp) in zip(axes.ravel(), COMBOS):
        t = tiles[_label(method, interp)][k]
        img = np.clip(np.round(t.image), 0, 255).astype(np.uint8)
        img[~t.footprint] = OUTSIDE
        img[t.footprint & ~t.filled] = HOLE
        y0 = int(np.clip(cy - chh // 2, 0, max(img.shape[0] - chh, 0)))
        x0 = int(np.clip(cx - cw // 2, 0, max(img.shape[1] - cw, 0)))
        crop = img[y0:y0 + chh, x0:x0 + cw]
        a.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        r = next(r for r in w.rows if r["method"] == method and r["interp"] == interp and r["frame"] == k)
        a.set_title(f"{_label(method, interp)}: {r['hole_fraction']:.1%} holes", fontsize=9)
    fig.suptitle(f"frame {k} (area stretch {cv.frames[k]['area_stretch']:.2f}), {cw} x {chh} canvas px near its "
                 f"outer edge; orange = hole, gray = outside the frame", fontsize=8, color=ps.TEXT2)
    w.save_figure(fig, "e5_holes_crop")
