"""
E4 RANSAC: 20 / 100 / 500 iterations x tau = 1 / 3 / 10 px — inliers, and variance over 10 runs.

For every adjacent pair, every (iterations, tau) runs RANSAC args.runs times with seeds
seed .. seed + runs - 1 (refit on, normalization on, as in the pipeline). Recorded per run:
    n_inliers        inliers of the returned H at ITS OWN tau
    n_inliers_eval   inliers of the returned H recounted at one common threshold (--tau-eval):
                     a larger tau admits more points by definition, so only this count compares
                     across tau
    reproj_px        check-point reprojection error (when check points exist)
Summary: mean, variance and std over the runs, per pair and averaged over pairs.
"""
import numpy as np

from pipeline import estimate_homography_ransac, reprojection_error
from pipeline.homography import transfer_error
from . import plotstyle as ps
from .common import start, adjacent_pairs, pair_points

ITERS = (20, 100, 500)
TAUS = (1.0, 3.0, 10.0)


def run(args):
    w, fs, cps = start(args, "E4", varies="iterations x tau, runs per setting")
    pairs = adjacent_pairs(fs)
    for (i, j) in pairs:
        pts = pair_points(args, fs, i, j)
        for it in ITERS:
            for tau in TAUS:
                for k in range(args.runs):
                    H, inl, info = estimate_homography_ransac(pts["src"], pts["dst"], n_iter=it, tau=tau,
                                                              refit=True, normalize=True, seed=args.seed + k)
                    row = {"pair": f"{i}-{j}", "iters": it, "tau": tau, "run": k, "n_matches": len(pts["src"]),
                           "n_inliers": info["n_inliers"],
                           "n_inliers_eval": int((transfer_error(H, pts["src"], pts["dst"]) < args.tau_eval).sum())}
                    if (i, j) in cps:
                        row["reproj_px"] = reprojection_error(H, cps[(i, j)])[0]
                    w.add_row(**row)
    w.save_metrics()

    has_cp = any("reproj_px" in r for r in w.rows)
    metrics = ["n_inliers", "n_inliers_eval"] + (["reproj_px"] if has_cp else [])
    by_pair, overall = [], []
    for it in ITERS:
        for tau in TAUS:
            per = []
            for (i, j) in pairs:
                rs = [r for r in w.rows if r["pair"] == f"{i}-{j}" and r["iters"] == it and r["tau"] == tau]
                d = {"pair": f"{i}-{j}", "iters": it, "tau": tau}
                for m in metrics:
                    v = np.array([r[m] for r in rs if m in r], float)
                    d[f"{m}_mean"], d[f"{m}_var"], d[f"{m}_std"] = float(v.mean()), float(v.var()), float(v.std())
                by_pair.append(d)
                per.append(d)
            o = {"iters": it, "tau": tau}
            for m in metrics:          # mean over pairs of the per-pair mean / variance
                o[f"{m}_mean"] = float(np.mean([d[f"{m}_mean"] for d in per]))
                o[f"{m}_var"] = float(np.mean([d[f"{m}_var"] for d in per]))
                o[f"{m}_std"] = float(np.mean([d[f"{m}_std"] for d in per]))
            overall.append(o)
    w.save_csv("table_by_pair.csv", by_pair)
    w.save_csv("table_overall.csv", overall)
    w.save_json("summary.json", {"overall": overall, "by_pair": by_pair, "tau_eval": args.tau_eval,
                                 "runs": args.runs, "note": "var/std are over runs, then averaged over pairs"})

    # ── figure: heatmaps over (iterations, tau), small multiples ──
    def grid(key):
        return np.array([[next(o[key] for o in overall if o["iters"] == it and o["tau"] == tau) for tau in TAUS]
                         for it in ITERS])
    panels = [("n_inliers_mean", "inliers at own tau (mean)", "{:.0f}"),
              ("n_inliers_eval_std", f"std of inliers at tau={args.tau_eval:g} over runs", "{:.1f}")]
    if has_cp:
        panels += [("reproj_px_mean", "check-point error, mean (px)", "{:.2f}"),
                   ("reproj_px_std", "check-point error, std over runs (px)", "{:.2f}")]
    fig, axes = ps.figure(3.1 * len(panels), 2.9, ncols=len(panels))
    axes = np.atleast_1d(axes)
    for ax, (key, title, fmt) in zip(axes, panels):
        ps.heatmap(ax, grid(key), ITERS, [f"{t:g}" for t in TAUS], fmt=fmt, title=title,
                   xlabel="tau (px)", ylabel="iterations")
    fig.suptitle(f"E4: {args.runs} runs per setting, averaged over {len(pairs)} pairs", fontsize=10)
    w.save_figure(fig, "e4_heatmaps")

    # ── figure: spread of the runs for one pair (dots = runs) ──
    if has_cp:
        p0 = f"{pairs[0][0]}-{pairs[0][1]}"
        fig, ax = ps.figure(6.4, 3.2)
        for k, tau in enumerate(TAUS):
            for n, it in enumerate(ITERS):
                v = [r["reproj_px"] for r in w.rows if r["pair"] == p0 and r["iters"] == it and r["tau"] == tau]
                xs = n + (k - 1) * 0.22 + np.random.default_rng(n * 10 + k).uniform(-0.05, 0.05, len(v))
                ax.scatter(xs, v, s=18, color=ps.SERIES[k], edgecolor="white", linewidth=0.6,
                           label=f"tau = {tau:g} px" if n == 0 else None, zorder=3)
        ax.set_xticks(range(len(ITERS)), [str(i) for i in ITERS])
        ax.set_xlabel("RANSAC iterations")
        ax.set_ylabel("check-point error (px)")
        ps.log_y(ax)
        ax.set_title(f"E4: every run, pair {p0}")
        ax.legend()
        w.save_figure(fig, "e4_runs_pair")

    for o in overall:
        s = f"  iters {o['iters']:3d} tau {o['tau']:4.1f}: inliers {o['n_inliers_mean']:7.1f} (var {o['n_inliers_var']:8.1f}), " \
            f"at tau_eval {o['n_inliers_eval_mean']:7.1f} (var {o['n_inliers_eval_var']:8.1f})"
        if has_cp:
            s += f", error {o['reproj_px_mean']:.3f} px (var {o['reproj_px_var']:.4f})"
        print(s)
    print(f"  -> {w.dir}")
