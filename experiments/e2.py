"""
E2 Ratio test: off / 0.6 / 0.75 / 0.9 — number of matches, inlier ratio, RANSAC iterations needed.

For every adjacent pair and ratio setting:
    n_matches            matches kept by the test (after removing repeated point pairs)
    inliers, inlier_ratio from RANSAC with a fixed budget (--iters, --tau), mean over --runs seeds
    iterations_needed    N = log(1 - 0.99) / log(1 - w^4) for the measured inlier ratio w (theory)
    iterations_adaptive  samples an adaptive RANSAC actually drew before its stopping rule was met
                         (capped at 100 000), mean over the runs
    reproj_px            check-point error of the returned H (when check points exist)
Also the distribution of d1/d2 for RANSAC inliers vs outliers with the test off (Lowe 2004, Fig. 11).
Inliers are judged by the estimated H, not by a known truth.
"""
import numpy as np

from pipeline import estimate_homography_ransac, reprojection_error
from pipeline.homography import iterations_needed
from . import plotstyle as ps
from .common import start, adjacent_pairs, pair_points

RATIOS = (None, 0.6, 0.75, 0.9)
ADAPTIVE_CAP = 100_000


def _label(r):
    return "off" if r is None else f"{r:g}"


def run(args):
    w, fs, cps = start(args, "E2", varies="ratio test off / 0.6 / 0.75 / 0.9")
    pairs = adjacent_pairs(fs)
    ratio_dists = {"inlier": [], "outlier": []}
    for (i, j) in pairs:
        for r in RATIOS:
            pts = pair_points(args, fs, i, j, ratio=r)
            n = len(pts["src"])
            row = {"pair": f"{i}-{j}", "ratio": _label(r), "n_matches_raw": pts["n_raw"], "n_matches": n}
            if n < 4:
                w.add_row(**row)
                continue
            inl_n, w_ratio, drawn, errs = [], [], [], []
            for k in range(args.runs):
                H, inl, info = estimate_homography_ransac(pts["src"], pts["dst"], n_iter=args.iters, tau=args.tau,
                                                          seed=args.seed + k)
                inl_n.append(info["n_inliers"])
                w_ratio.append(info["inlier_ratio"])
                _, _, ad = estimate_homography_ransac(pts["src"], pts["dst"], n_iter=ADAPTIVE_CAP, tau=args.tau,
                                                      adaptive=True, seed=args.seed + k)
                drawn.append(ad["iterations"])
                if (i, j) in cps:
                    errs.append(reprojection_error(H, cps[(i, j)])[0])
                if r is None and k == 0:
                    ratio_dists["inlier"] += pts["ratio"][inl].tolist()
                    ratio_dists["outlier"] += pts["ratio"][~inl].tolist()
            wr = float(np.mean(w_ratio))
            row.update(inliers=float(np.mean(inl_n)), inlier_ratio=wr, iterations_needed=iterations_needed(wr),
                       iterations_adaptive=float(np.mean(drawn)), iterations_adaptive_max=int(np.max(drawn)))
            if errs:
                row["reproj_px"] = float(np.mean(errs))
            w.add_row(**row)
    w.save_metrics()

    overall = []
    for r in RATIOS:
        rs = [x for x in w.rows if x["ratio"] == _label(r) and "inliers" in x]
        if not rs:
            continue
        o = {"ratio": _label(r)}
        for key in ("n_matches", "inliers", "inlier_ratio", "iterations_needed", "iterations_adaptive", "reproj_px"):
            v = [x[key] for x in rs if key in x]
            if v:
                o[key + "_mean"] = float(np.mean(v))
        overall.append(o)
    w.save_csv("table_overall.csv", overall)
    w.save_json("summary.json", {"overall": overall, "per_pair": w.rows, "p": 0.99, "sample_size": 4,
                                 "adaptive_cap": ADAPTIVE_CAP})

    # ── figure 1: matches vs inliers, inlier ratio, iterations (three panels, one measure each) ──
    labels = [o["ratio"] for o in overall]
    x = np.arange(len(labels))
    fig, axes = ps.figure(9.6, 3.0, ncols=3)
    b1 = axes[0].bar(x - 0.2, [o["n_matches_mean"] for o in overall], 0.38, color=ps.SERIES[0], label="matches")
    b2 = axes[0].bar(x + 0.2, [o["inliers_mean"] for o in overall], 0.38, color=ps.SERIES[1], label="RANSAC inliers")
    ps.bar_labels(axes[0], list(b1) + list(b2), "{:.0f}")
    axes[0].set_title("matches per pair (mean)")
    axes[0].legend(fontsize=8)
    b = axes[1].bar(x, [100 * o["inlier_ratio_mean"] for o in overall], 0.55, color=ps.SERIES[0])
    ps.bar_labels(axes[1], b, "{:.0f}%")
    axes[1].set_title("inlier ratio w")
    axes[1].set_ylim(0, 105)
    axes[2].plot(x, [o["iterations_needed_mean"] for o in overall], "-o", color=ps.SERIES[0], label="theory  log(1-p)/log(1-w^4)")
    axes[2].plot(x, [o["iterations_adaptive_mean"] for o in overall], "-s", color=ps.SERIES[1], label="adaptive RANSAC, drawn")
    ps.log_y(axes[2])
    axes[2].set_title("RANSAC iterations needed (p = 0.99)")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlabel("ratio threshold")
    w.save_figure(fig, "e2_ratio_sweep")

    # ── figure 2: d1/d2 of inliers vs outliers with the test off ──
    if ratio_dists["inlier"]:
        fig, ax = ps.figure(6.0, 3.0)
        bins = np.linspace(0, 1, 41)
        for k, name in enumerate(("inlier", "outlier")):
            v = np.array(ratio_dists[name])
            if len(v):
                ax.hist(v, bins=bins, color=ps.SERIES[k], alpha=0.75, label=f"RANSAC {name}s (n={len(v)})",
                        edgecolor="white", linewidth=0.5)
        for r in (0.6, 0.75, 0.9):
            ax.axvline(r, color=ps.TEXT2, linewidth=1, linestyle="--")
            ax.text(r, ax.get_ylim()[1] * 0.95, f" {r:g}", color=ps.TEXT2, fontsize=8, va="top")
        ax.set_xlabel("d1 / d2 (nearest / second-nearest distance)")
        ax.set_ylabel("matches")
        ax.set_title("E2: ratio of distances, test off, all pairs")
        ax.legend()
        w.save_figure(fig, "e2_ratio_histogram")

    for o in overall:
        print(f"  ratio {o['ratio']:>4s}: matches {o['n_matches_mean']:7.1f}, inliers {o['inliers_mean']:7.1f}, "
              f"w {o['inlier_ratio_mean']:.2f}, N theory {o['iterations_needed_mean']:.0f}, "
              f"adaptive drew {o['iterations_adaptive_mean']:.0f}"
              + (f", error {o['reproj_px_mean']:.3f} px" if "reproj_px_mean" in o else ""))
    print(f"  -> {w.dir}")
