"""
E9 Parallax: run the same pipeline on Set 2 (walking 2-3 m sideways past a near object) — where
and how it breaks.

A homography maps one image to another exactly only when the camera rotates about its centre or
the scene is a single plane. Walking sideways violates the first; a near object in front of a far
background violates the second, so points at different depths move by different amounts
(parallax ~ baseline / depth) and no single H fits them all.

Every stage of the pipeline runs on Set 2 with the defaults, and a failure is recorded instead of
stopping the run. Per pair:
    inliers / inlier ratio of the best homography (plane 1), compared with Set 1
    residuals    transfer error of every match under plane 1 (Set 1 vs. Set 2 histogram)
    plane 2      RANSAC again on the outliers of plane 1: a second large consensus set means a
                 second plane (typically the near object)
    shift        median image motion of the matches in plane 1 and in plane 2 (parallax)
Then the panorama is built. Blending counts as broken when the strongest local ghost of adjacent
frames (|I1 - gain I2| averaged over a 61 px box, median over seams) is more than twice Set 1's;
the fraction of the overlap misaligned by more than 30 gray levels and the whole-band ghosting are
reported with it. (Whole-band ghosting alone grows with the overlap width, which is large in Set 1
as well, so it is not used for the verdict.)

Outputs (results/E9/): metrics.csv (pair), stages.csv, summary.json, figs/.
"""
import numpy as np
import cv2

from pipeline import estimate_homography_ransac, warp_image, blend_images
from pipeline.homography import transfer_error
from pipeline.io_utils import load_frame_set
from . import plotstyle as ps
from .common import start, pair_points, build_canvas, to_u8, add_legend, seam_centre

BLUE, ORANGE, AQUA = (224, 125, 37), (48, 114, 244), (148, 184, 0)     # BGR of the series colours


def _ransac(args, src, dst):
    return estimate_homography_ransac(src, dst, n_iter=args.iters, tau=args.tau, refit=True, normalize=True,
                                      seed=args.seed)


def _pairs(args, fs, label, w=None):
    """Plane 1 / plane 2 analysis of every adjacent pair. Returns (rows, residuals, drawings)."""
    rows, resid, draw = [], [], {}
    for i in range(len(fs) - 1):
        pts = pair_points(args, fs, i, i + 1)
        src, dst = pts["src"], pts["dst"]
        row = {"set": label, "pair": f"{i}-{i + 1}", "n_matches": len(src)}
        if len(src) < 4:
            row["failed"] = "fewer than 4 matches"
            rows.append(row)
            continue
        H, inl, info = _ransac(args, src, dst)
        err = transfer_error(H, src, dst)
        resid.append(err)
        shift = np.linalg.norm(dst - src, axis=1)
        row.update(n_inliers=int(info["n_inliers"]), inlier_ratio=float(info["inlier_ratio"]),
                   residual_median_inliers=float(np.median(err[inl])), residual_median_all=float(np.median(err)),
                   shift_plane1_px=float(np.median(shift[inl])))
        plane2 = np.zeros(len(src), bool)
        out = np.nonzero(~inl)[0]
        if len(out) >= 8:
            _, inl2, info2 = _ransac(args, src[out], dst[out])
            plane2[out[inl2]] = True
            row.update(n_plane2=int(inl2.sum()), plane2_ratio=float(inl2.sum() / len(src)),
                       shift_plane2_px=float(np.median(shift[plane2])) if plane2.any() else float("nan"))
        else:
            row.update(n_plane2=0, plane2_ratio=0.0, shift_plane2_px=float("nan"))
        row["failed"] = ""
        rows.append(row)
        draw[(i, i + 1)] = (src, dst, inl, plane2)
    return rows, resid, draw


def _blend_ghosting(args, fs):
    st = build_canvas(args, fs)
    cv = st["canvas"]
    size = (cv.width, cv.height)
    warped = [warp_image(fs.load(i), st["H_canvas"][i], size) for i in range(len(fs))]
    pano, _, info = blend_images(warped, size, band="whole")
    return st, warped, to_u8(pano), info


def _canvas_gray(wp, size):
    g = np.zeros((size[1], size[0]), np.float32)
    m = np.zeros((size[1], size[0]), bool)
    th, tw = wp.filled.shape
    im = wp.image
    g[wp.y0:wp.y0 + th, wp.x0:wp.x0 + tw] = 0.114 * im[..., 0] + 0.587 * im[..., 1] + 0.299 * im[..., 2]
    m[wp.y0:wp.y0 + th, wp.x0:wp.x0 + tw] = wp.filled
    return g, m


def _misalignment(warped, k, size, gain, win=61, thresh=30.0):
    """How badly frames k-1 and k disagree where they overlap, after removing the exposure gain:
        worst_spot   canvas point where |g1 - gain g2|, averaged over a win x win box (integral
                     image), is largest: the place to look at a parallax ghost
        worst_mean   that box average (gray levels): the strongest local ghost
        misaligned   fraction of the overlap with |g1 - gain g2| > thresh gray levels
    Both do not depend on the blending band or on how wide the overlap is."""
    g1, m1 = _canvas_gray(warped[k - 1], size)
    g2, m2 = _canvas_gray(warped[k], size)
    ov = m1 & m2
    if not ov.any():
        return {"worst_spot": seam_centre(warped, k, size), "worst_mean": float("nan"), "misaligned": float("nan")}
    d = np.where(ov, np.abs(g1 - gain * g2), 0.0)

    def box(a):
        ii = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        h, w = a.shape
        r = win // 2
        y0, y1 = np.clip(np.arange(h) - r, 0, h), np.clip(np.arange(h) + r + 1, 0, h)
        x0, x1 = np.clip(np.arange(w) - r, 0, w), np.clip(np.arange(w) + r + 1, 0, w)
        return ii[y1][:, x1] - ii[y0][:, x1] - ii[y1][:, x0] + ii[y0][:, x0]
    n = box(ov.astype(np.float64))
    score = box(d) / np.maximum(n, 1.0)
    score[n < 0.5 * win * win] = 0                                   # mostly inside the overlap
    y, x = np.unravel_index(np.argmax(score), score.shape)
    return {"worst_spot": (int(x), int(y)), "worst_mean": float(score[y, x]),
            "misaligned": float(np.mean(d[ov] > thresh))}


def run(args):
    w, fs1, _ = start(args, "E9", varies="Set 2 (parallax) through the Set 1 pipeline")
    fs2 = load_frame_set(args.set2)
    stages = []

    def stage(name, ok, detail):
        stages.append({"stage": name, "ok": ok, "detail": detail})
        print(f"  [{'ok' if ok else 'BROKE'}] {name}: {detail}")

    # ── matching + homography per pair, Set 1 for comparison ──
    rows1, res1, _ = _pairs(args, fs1, "set1")
    rows2, res2, draw2 = _pairs(args, fs2, "set2")
    for r in rows1 + rows2:
        w.add_row(**r)
    good = [r for r in rows2 if not r["failed"]]
    stage("matching", len(good) == len(rows2),
          f"{len(good)}/{len(rows2)} pairs with >= 4 matches, median {np.median([r['n_matches'] for r in rows2]):.0f} matches")
    if good:
        r1 = np.mean([r["inlier_ratio"] for r in rows1 if not r["failed"]]) if rows1 else float("nan")
        r2 = np.mean([r["inlier_ratio"] for r in good])
        stage("homography", r2 > 0.5,
              f"inlier ratio Set 2 {r2:.2f} vs Set 1 {r1:.2f}; second plane holds "
              f"{np.mean([r['plane2_ratio'] for r in good]):.0%} of the matches on average")

    # ── chaining, canvas, warping, blending ──
    seams = {}
    for label, fs in (("set1", fs1), ("set2", fs2)):
        try:
            st, warped, pano, info = _blend_ghosting(args, fs)
        except Exception as e:                       # record where the pipeline stops
            if label == "set2":
                stage("panorama", False, f"{type(e).__name__}: {e}")
            continue
        cv = st["canvas"]
        size = (cv.width, cv.height)
        for sm in info:                              # local misalignment per seam (see _misalignment)
            m = _misalignment(warped, sm["frame"], size, sm["gain"])
            sm["worst_spot"], sm["worst_mean"], sm["misaligned"] = m["worst_spot"], m["worst_mean"], m["misaligned"]
        seams[label] = info
        if label == "set2":
            stage("chaining + canvas", not any(f["diverged"] for f in cv.frames),
                  f"canvas {cv.width} x {cv.height}, area stretch "
                  + ", ".join(f"{f['area_stretch']:.2f}" for f in cv.frames))
            w.save_image("figs/e9_panorama_set2.jpg", pano)
            if info:
                worst = max(info, key=lambda sm: sm["worst_mean"])
                c = worst["worst_spot"]
                if c is not None:
                    hw, hh = 320, 220
                    x0 = int(np.clip(c[0] - hw, 0, max(cv.width - 2 * hw, 0)))
                    y0 = int(np.clip(c[1] - hh, 0, max(cv.height - 2 * hh, 0)))
                    w.save_image(f"figs/e9_seam_{worst['frame'] - 1}-{worst['frame']}_crop.jpg",
                                 pano[y0:y0 + 2 * hh, x0:x0 + 2 * hw])
    if seams.get("set2") and seams.get("set1"):
        # Judged on the local misalignment of adjacent frames, not on the whole-band ghosting: the
        # latter grows with the overlap width, which is large in Set 1 too (overlap 0.8).
        med = {k: (float(np.median([sm["worst_mean"] for sm in v])), float(np.median([sm["misaligned"] for sm in v])))
               for k, v in seams.items()}
        (w1, a1), (w2, a2) = med["set1"], med["set2"]
        g1 = np.mean([sm["ghosting"] for sm in seams["set1"]])
        g2 = np.mean([sm["ghosting"] for sm in seams["set2"]])
        stage("blending", not (w2 > 2 * w1),
              f"strongest local ghost (61 px box, median over seams) Set 2 {w2:.1f} vs Set 1 {w1:.1f} gray levels "
              f"({w2 / w1:.1f}x); overlap misaligned by > 30 gray levels {a2:.1%} vs {a1:.1%}; "
              f"whole-band ghosting {g2:.2f} vs {g1:.2f}")
    w.save_metrics()
    w.save_csv("stages.csv", stages)
    w.save_json("summary.json", {"stages": stages, "pairs": rows1 + rows2,
                                 "seams": {k: v for k, v in seams.items()}})
    _figures(w, fs2, draw2, rows2, res1, res2, args.tau)
    print(f"  -> {w.dir}")


def _figures(w, fs2, draw2, rows2, res1, res2, tau):
    # 1. where it breaks: motion of every match in the second frame, by plane
    good = [r for r in rows2 if not r["failed"]]
    if good:
        worst = min(good, key=lambda r: r["inlier_ratio"])
        i, j = (int(v) for v in worst["pair"].split("-"))
        src, dst, inl, p2 = draw2[(i, j)]
        img = (fs2.load(j).astype(np.float32) * 0.55 + 255 * 0.45).astype(np.uint8)    # faded, marks stand out
        groups = [(~inl & ~p2, ORANGE), (p2, AQUA), (inl, BLUE)]
        for m, col in groups:
            for p, q in zip(src[m], dst[m]):
                cv2.line(img, (int(round(p[0])), int(round(p[1]))), (int(round(q[0])), int(round(q[1]))), col, 1,
                         cv2.LINE_AA)
                cv2.circle(img, (int(round(q[0])), int(round(q[1]))), 3, col, -1, cv2.LINE_AA)
        img = add_legend(img, [
            (BLUE, f"plane 1 (best homography): {int(inl.sum())} matches, median motion {worst['shift_plane1_px']:.0f} px"),
            (AQUA, f"plane 2 (RANSAC on the rest): {int(p2.sum())} matches"
                   + (f", median motion {worst['shift_plane2_px']:.0f} px" if p2.any() else "")),
            (ORANGE, f"neither: {int((~inl & ~p2).sum())} matches"),
            (None, f"frame {j} of Set 2; lines: motion from frame {i} (same pixel coordinates)")])
        w.save_image(f"figs/e9_planes_pair_{i}-{j}.jpg", img)

    # 2. residuals of every match under the best homography, Set 1 vs Set 2
    if res1 and res2:
        e1 = np.clip(np.concatenate(res1), 1e-2, 1e3)
        e2 = np.clip(np.concatenate(res2), 1e-2, 1e3)
        bins = np.logspace(-2, 3, 51)
        fig, ax = ps.figure(7, 3.2)
        for k, (e, lab) in enumerate(((e1, "Set 1 (rotation in place)"), (e2, "Set 2 (walking, near object)"))):
            ax.hist(e, bins=bins, weights=np.full(len(e), 100 / len(e)), color=ps.SERIES[k], alpha=0.75,
                    label=f"{lab}: {np.mean(e < tau):.0%} within tau", edgecolor="white", linewidth=0.4)
        ax.axvline(tau, color=ps.TEXT2, linestyle=(0, (4, 3)), linewidth=1)
        ax.annotate(f"tau = {tau:g} px", (tau, ax.get_ylim()[1] * 0.92), xytext=(4, 0), textcoords="offset points",
                    fontsize=7, color=ps.TEXT2)
        ax.set_xscale("log")
        ax.set_xlabel("transfer error under the best homography (px, log)")
        ax.set_ylabel("% of matches")
        ax.set_title("E9: how well one homography explains all matches")
        ax.legend(fontsize=8)
        w.save_figure(fig, "e9_residuals")
