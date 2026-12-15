"""
E1a Detector: Harris at a fixed scale vs. the SIFT detector, both described with the same SIFT
descriptor (--sift preset) and matched with the same ratio test (--ratio).

Test pairs
  * one frame (--test-frame, default the middle one) and its copies downscaled by 1.5x, 2x, 3x,
    made and scored by test_pairs.py (unmodified): correct = within --tol px of the exact answer;
  * every adjacent pair of Set 1 that has check points. Their exact answer is unknown, so the
    homography fitted to the five hand-marked points stands in for it, with a looser tolerance
    (--tol-adjacent, default 3 px) because the marked points carry about a pixel of click error.
    The residual of that fit is reported so the tolerance can be judged.

Repeated point pairs (multi_orient) are removed before counting (common.score_matches).

Outputs (results/E1a/): metrics.csv (detector x test pair), table_summary.csv, summary.json, figs/.
"""
import time

import numpy as np
import cv2

from pipeline import detect, describe_sift, homography_from_checkpoints, reprojection_error
from . import plotstyle as ps
from .common import (start, sift_config, adjacent_pairs, test_frame_index, test_copies, copy_features,
                     frame_features, score_matches, public, draw_matches, add_legend)

DETECTORS = [("harris", "Harris (fixed scale)"), ("sift", "SIFT detector")]


def _u8(gray):
    return cv2.cvtColor(np.clip(gray * 255 + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def run(args):
    cfg = sift_config(args)
    w, fs, cps = start(args, "E1a", varies="detector: harris vs sift", descriptor=cfg.describe())
    t = test_frame_index(args, fs)
    gray = fs.load(t, gray=True)
    copies = test_copies(gray, angles=())                  # E1a: the downscaled copies only
    print(f"  descriptor: {cfg.describe()}, test frame {t}, ratio {args.ratio}")

    # ── timing on the test frame (uncached) ──
    # detection and description timed apart: the descriptor builds the scale space itself for
    # Harris points, which would otherwise be counted as Harris time
    timing = {}
    for det, _ in DETECTORS:
        t0 = time.perf_counter()
        if det == "sift":
            kp, ss = detect(gray, "sift", cfg=cfg, return_scale_space=True)
        else:
            kp, ss = detect(gray, "harris"), None
        t1 = time.perf_counter()
        kp_d, _ = describe_sift(gray, kp, cfg, scale_space=ss)
        t2 = time.perf_counter()
        timing[det] = {"detect_s": t1 - t0, "describe_s": t2 - t1, "n_keypoints": len(kp),
                       "n_described": len(kp_d)}

    # ── downscaled copies ──
    drawn = {}
    for det, _ in DETECTORS:
        fa = frame_features(args, fs, t, det, cfg)
        for name, img, T in copies:
            fb = copy_features(args, fs, t, name, img, det, cfg)
            r = score_matches(fa, fb, T, args.ratio, args.tol)
            w.add_row(detector=det, test=name, kind="downscaled", tol_px=args.tol, **public(r))
            if name == copies[-1][0]:
                drawn[det] = (img, fa, fb, r)

    # ── adjacent frames, scored against the check-point homography ──
    cp_fit = {}
    for (i, j) in adjacent_pairs(fs):
        if (i, j) not in cps or len(cps[(i, j)]) < 4:
            continue
        H = homography_from_checkpoints(cps[(i, j)])
        cp_fit[f"{i}-{j}"] = {"residual_mean_px": reprojection_error(H, cps[(i, j)])[0], "n_points": len(cps[(i, j)])}
        for det, _ in DETECTORS:
            r = score_matches(frame_features(args, fs, i, det, cfg), frame_features(args, fs, j, det, cfg),
                              H, args.ratio, args.tol_adjacent)
            w.add_row(detector=det, test=f"adjacent {i}-{j}", kind="adjacent", tol_px=args.tol_adjacent, **public(r))
    if not cp_fit:
        print("  no check points: adjacent pairs skipped (only the downscaled copies are scored)")
    w.save_metrics()

    # ── summary: adjacent pairs averaged into one column ──
    groups = [n for n, _, _ in copies] + (["adjacent (mean)"] if cp_fit else [])
    def rows_of(det, g):
        return [r for r in w.rows if r["detector"] == det and
                (r["test"] == g if g != "adjacent (mean)" else r["kind"] == "adjacent")]
    table = []
    for det, _ in DETECTORS:
        for g in groups:
            rs = rows_of(det, g)
            table.append({"detector": det, "test": g, "n_pairs": len(rs),
                          "n_correct": float(np.mean([r["n_correct"] for r in rs])),
                          "n_matches": float(np.mean([r["n_matches"] for r in rs])),
                          "precision": float(np.mean([r["precision"] for r in rs])),
                          "n_kp_a": float(np.mean([r["n_kp_a"] for r in rs])),
                          "n_kp_b": float(np.mean([r["n_kp_b"] for r in rs]))})
    w.save_csv("table_summary.csv", table)
    w.save_json("summary.json", {"descriptor": cfg.describe(), "test_frame": t, "timing": timing,
                                 "checkpoint_fit": cp_fit, "table": table})

    # ── figure 1: correct matches and precision per test pair ──
    fig, axes = ps.figure(10, 3.4, ncols=2)
    x = np.arange(len(groups))
    for k, (det, label) in enumerate(DETECTORS):
        vals = {r["test"]: r for r in table if r["detector"] == det}
        b = axes[0].bar(x + (k - 0.5) * 0.38, [vals[g]["n_correct"] for g in groups], 0.36,
                        color=ps.SERIES[k], label=label)
        ps.bar_labels(axes[0], b, "{:.0f}")
        b = axes[1].bar(x + (k - 0.5) * 0.38, [100 * vals[g]["precision"] for g in groups], 0.36,
                        color=ps.SERIES[k], label=label)
        ps.bar_labels(axes[1], b, "{:.0f}%")
    axes[0].set_title("correct matches")
    axes[1].set_title("precision (correct / matches)")
    axes[0].set_ylim(0, 1.12 * max(r["n_correct"] for r in table))
    axes[1].set_ylim(0, 112)
    for ax in axes:
        ax.set_xticks(x, groups)
    axes[0].legend(*axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0, 1.08),
                   ncol=2, fontsize=8)
    fig.suptitle(f"E1a: frame {t} vs. its downscaled copies, and adjacent frames\n"
                 f"descriptor: {cfg.describe()}", fontsize=8, color=ps.TEXT2, x=0.99, ha="right")
    w.save_figure(fig, "e1a_correct_matches")

    # ── figure 2: the matches on the 3x copy, correct in blue, wrong in orange ──
    panels = []
    for det, label in DETECTORS:
        img, (ka, _), (kb, _), r = drawn[det]
        m, ok = r["_matches"], r["_ok"]
        pic = draw_matches(_u8(gray), _u8(img), ka.xy[m[:, 0]], kb.xy[m[:, 1]], inliers=ok)
        panels.append(add_legend(pic, [((224, 125, 37), f"{label}: {int(ok.sum())} correct"),
                                       ((48, 114, 244), f"{label}: {int((~ok).sum())} wrong")]))
    w.save_image(f"figs/e1a_matches_{copies[-1][0].replace(' ', '_')}.jpg", np.vstack(panels))

    for row in table:
        print(f"  {row['detector']:6s} {row['test']:16s} correct {row['n_correct']:7.1f} of {row['n_matches']:7.1f}"
              f"  precision {row['precision']:.2f}")
    for det, tm in timing.items():
        print(f"  {det:6s} detect {tm['detect_s']:.2f} s ({tm['n_keypoints']} key points), "
              f"describe {tm['describe_s']:.2f} s ({tm['n_described']} descriptors)")
    for k, v in cp_fit.items():
        print(f"  check-point homography {k}: residual {v['residual_mean_px']:.2f} px on {v['n_points']} points")
    print(f"  -> {w.dir}")
