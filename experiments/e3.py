"""
E3 Homography: the 4-point RANSAC model vs. refitting on all inliers, with and without coordinate
normalization — reprojection error on the five hand-marked check points of each pair.

For every adjacent pair with check points and every run (seed + k), RANSAC runs once with
normalization and once without. With the same seed both draw the same 4-point samples, so the
comparison is paired; each run gives both the best sample's model (H_sample) and the refit
(H_refit). The spread of the inliers is recorded because the effect of normalization on the refit
depends on how widely the points cover the frame (docs/dev_log.md, 2026-12-15).

Outputs (results/E3/): metrics.csv (pair x run x model x normalize), summary.json, figs/.
"""
import numpy as np
import cv2

from pipeline import apply_homography, estimate_homography_ransac, reprojection_error
from pipeline.homography import normalization_transform, transfer_error, _apply
from . import plotstyle as ps
from .common import start, adjacent_pairs, pair_points, spread, draw_checkpoints

MODELS = [("4-point", "H_sample"), ("refit", "H_refit")]


def _cond_A(src, dst, normalize):
    """sigma_1 / sigma_8 of the DLT matrix A built from these points (how badly scaled A is)."""
    if normalize:
        src, dst = _apply(normalization_transform(src), src), _apply(normalization_transform(dst), dst)
    x, y, xp, yp = src[:, 0], src[:, 1], dst[:, 0], dst[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    A = np.r_[np.c_[-x, -y, -o, z, z, z, xp * x, xp * y, xp], np.c_[z, z, z, -x, -y, -o, yp * x, yp * y, yp]]
    s = np.linalg.svd(A, compute_uv=False)
    return float(s[0] / s[-2])


def run(args):
    w, fs, cps = start(args, "E3", varies="4-point vs refit x normalize on/off")
    pairs = [p for p in adjacent_pairs(fs) if p in cps]
    if not pairs:
        print("E3 needs check points for adjacent pairs (--checkpoints)")
        return
    width, height = fs.sizes[0]
    per_pair = {}
    for (i, j) in pairs:
        pts = pair_points(args, fs, i, j)
        for normalize in (True, False):
            for k in range(args.runs):
                H, inl, info = estimate_homography_ransac(pts["src"], pts["dst"], n_iter=args.iters, tau=args.tau,
                                                          refit=True, normalize=normalize, seed=args.seed + k)
                sx, sy = spread(pts["src"][inl], width, height)
                for model, key in MODELS:
                    err, per_point = reprojection_error(info[key], cps[(i, j)])
                    w.add_row(pair=f"{i}-{j}", run=k, model=model, normalize=normalize, reproj_px=err,
                              reproj_max_px=float(per_point.max()), n_matches=len(pts["src"]),
                              n_inliers=info["n_inliers_sample"] if model == "4-point" else info["n_inliers"],
                              inlier_spread_x=sx, inlier_spread_y=sy)
                if k == 0:
                    per_pair.setdefault((i, j), {})[normalize] = info
        mask = transfer_error(per_pair[(i, j)][True]["H_refit"], pts["src"], pts["dst"]) < args.tau
        per_pair[(i, j)]["cond"] = {"raw": _cond_A(pts["src"][mask], pts["dst"][mask], False),
                                    "normalized": _cond_A(pts["src"][mask], pts["dst"][mask], True)}
        if args.cross_check:      # debugging only: OpenCV least squares on the same inliers
            Hcv, _ = cv2.findHomography(pts["src"][mask], pts["dst"][mask], 0)
            per_pair[(i, j)]["cv2_refit_px"] = reprojection_error(Hcv, cps[(i, j)])[0]
    w.save_metrics()

    # ── summary ──
    rows = w.rows
    def sel(model, nz, pair=None):
        return np.array([r["reproj_px"] for r in rows if r["model"] == model and r["normalize"] == nz
                         and (pair is None or r["pair"] == pair)])
    table = []
    for model, _ in MODELS:
        for nz in (True, False):
            v = sel(model, nz)
            table.append({"model": model, "normalize": nz, "mean_px": float(v.mean()), "median_px": float(np.median(v)),
                          "std_px": float(v.std()), "n": int(len(v))})
    pair_table = []
    for (i, j) in pairs:
        row = {"pair": f"{i}-{j}"}
        for model, _ in MODELS:
            for nz in (True, False):
                row[f"{model}{'_norm' if nz else '_raw'}_mean_px"] = float(sel(model, nz, f"{i}-{j}").mean())
        sp = [r for r in rows if r["pair"] == f"{i}-{j}" and r["model"] == "refit" and r["normalize"]]
        row["inlier_spread_x"] = float(np.mean([r["inlier_spread_x"] for r in sp]))
        row["inlier_spread_y"] = float(np.mean([r["inlier_spread_y"] for r in sp]))
        row["cond_A_raw"] = per_pair[(i, j)]["cond"]["raw"]
        row["cond_A_normalized"] = per_pair[(i, j)]["cond"]["normalized"]
        if args.cross_check:
            row["cv2_refit_px"] = per_pair[(i, j)]["cv2_refit_px"]
        pair_table.append(row)
    w.save_csv("table_by_setting.csv", table)
    w.save_csv("table_by_pair.csv", pair_table)
    w.save_json("summary.json", {"by_setting": table, "by_pair": pair_table,
                                 "settings": {"iters": args.iters, "tau": args.tau, "runs": args.runs,
                                              "ratio": args.ratio, "sift": args.sift}})

    # ── figure 1: mean error per pair, four settings ──
    labels = [("4-point", True, "4-point, normalized"), ("4-point", False, "4-point, raw"),
              ("refit", True, "refit, normalized"), ("refit", False, "refit, raw")]
    fig, ax = ps.figure(6.6, 3.4)
    x = np.arange(len(pairs))
    bw = 0.8 / len(labels)
    for k, (model, nz, lab) in enumerate(labels):
        means = [sel(model, nz, f"{i}-{j}").mean() for i, j in pairs]
        stds = [sel(model, nz, f"{i}-{j}").std() for i, j in pairs]
        ax.bar(x + (k - 1.5) * bw, means, bw * 0.92, yerr=stds, color=ps.SERIES[k], label=lab,
               error_kw={"elinewidth": 1, "ecolor": ps.TEXT2, "capsize": 2})
    ax.set_xticks(x, [f"{i}-{j}" for i, j in pairs])
    ax.set_xlabel("frame pair")
    ax.set_ylabel("check-point reprojection error (px)")
    ax.set_title(f"E3: mean over {args.runs} RANSAC runs (bars: ±1 std)", pad=26)
    ax.legend(ncols=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.99), frameon=False)
    w.save_figure(fig, "e3_error_by_pair")

    # ── figure 2: check points of the first pair, 4-point vs refit (normalized, run 0) ──
    (i, j) = pairs[0]
    info = per_pair[(i, j)][True]
    cp = cps[(i, j)]
    vis = draw_checkpoints(fs.load(j), cp[:, 2:], [apply_homography(info["H_sample"], cp[:, :2]),
                                                    apply_homography(info["H_refit"], cp[:, :2])],
                           [f"4-point: {reprojection_error(info['H_sample'], cp)[0]:.2f} px",
                            f"refit: {reprojection_error(info['H_refit'], cp)[0]:.2f} px",
                            "rings: hand-marked point in the second frame"])
    w.save_image(f"figs/e3_checkpoints_pair_{i}-{j}.jpg", vis)

    for t in table:
        print(f"  {t['model']:8s} normalize={str(t['normalize']):5s}: mean {t['mean_px']:.3f} px, "
              f"median {t['median_px']:.3f} px (n={t['n']})")
    print(f"  -> {w.dir}")
