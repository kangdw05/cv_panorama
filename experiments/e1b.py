"""
E1b Improving your SIFT: start from the lecture version, add the improvements one at a time on the
downscaled (1.5x, 2x, 3x) and rotated (15, 30, 90 deg) copies of one frame (test_pairs.py), then
remove each improvement from the final version (leave-one-out).

Step phase (greedy, in --e1b-order or the config.py order)
    current = lecture
    for each improvement: try current + improvement; keep it when it helps, else drop it.
"Helps" is decided on the totals over the six copies, with an explicit rule (KEEP_*): correct
matches rise by >= 1% without precision falling by more than 1 point, or precision rises by >= 1
point without correct matches falling by more than 1%. The two normalisations (norm_clip,
norm_root) are alternatives for the last step of the descriptor: trying norm_root after norm_clip
was kept means "RootSIFT instead of clipping".

Leave-one-out phase
    for each improvement in the final version: final with that improvement switched back to the
    lecture setting.

The selected final version is what pipeline/config.py FINAL should hold for E2-E9; the run prints a
warning when they differ. All versions use the same frame, copies, ratio test (--ratio) and
tolerance (--tol), so only the improvement differs between rows. Repeated point pairs
(multi_orient) are removed before counting.

Outputs (results/E1b/): metrics.csv (version x copy), table_steps.csv, table_leave_one_out.csv,
summary.json, figs/.
"""
import numpy as np

from pipeline.config import LECTURE, FINAL, E1B_IMPROVEMENTS, improvement_off
from . import plotstyle as ps
from .common import start, test_frame_index, test_copies, copy_features, frame_features, score_matches, public

KEEP_GAIN = 0.01        # relative change in correct matches
KEEP_PREC = 0.01        # change in precision (fraction, 0.01 = 1 point)

# The failure each improvement is meant to fix: the hypothesis to check against the lecture row
# of this experiment (the report states what was actually observed).
MOTIVATION = {
    "scale_range": "lecture scale space spans only 2 octaves (sigma 1.6 to 6.4 px): a feature found at "
                   "sigma s in the frame appears at s/3 in the 3x copy, below the finest scale searched",
    "subpixel": "extrema sit on the sample grid of their octave: position error up to 0.5 * 2^o px, "
                "beyond the 2 px tolerance in coarse octaves",
    "edge_filter": "DoG also responds along edges, where the position along the edge is poorly defined",
    "orient_interp": "36 bins of 10 deg without interpolation: the dominant orientation is quantised "
                     "and jumps between bins under rotation",
    "multi_orient": "points with two similar gradient directions get one orientation, which can flip "
                    "between the frame and its rotated copy",
    "desc_interp": "fixed 16x16 window at the octave's pixel size ignores the scale within an octave, and "
                   "hard binning makes the descriptor jump with sub-pixel shifts and small rotations",
    "norm_clip": "a few large gradients (strong edges, lighting) dominate the unit-length vector",
    "norm_root": "Euclidean distance between histograms is dominated by the largest bins "
                 "(Hellinger kernel instead, Arandjelovic & Zisserman 2012)",
}


def _order(args):
    names = [n for n, _ in E1B_IMPROVEMENTS]
    if not args.e1b_order:
        return names
    order = [s.strip() for s in args.e1b_order.split(",") if s.strip()]
    bad = [s for s in order if s not in names]
    if bad:
        raise SystemExit(f"--e1b-order: unknown improvement(s) {bad}; choose from {names}")
    return order + [n for n in names if n not in order]     # anything left out is tried last


def _helps(new, old):
    dc = (new["total_correct"] - old["total_correct"]) / max(old["total_correct"], 1)
    dp = new["mean_precision"] - old["mean_precision"]
    return (dc >= KEEP_GAIN and dp >= -KEEP_PREC) or (dp >= KEEP_PREC and dc >= -KEEP_GAIN)


def run(args):
    w, fs, _ = start(args, "E1b", varies="SIFT improvements: add one at a time, then leave one out")
    t = test_frame_index(args, fs)
    copies = test_copies(fs.load(t, gray=True))
    names = [n for n, _, _ in copies]
    changes = dict(E1B_IMPROVEMENTS)
    cache = {}

    def evaluate(cfg, label, phase, improvement=""):
        if cfg not in cache:
            print(f"  {label} ...", flush=True)
            fa = frame_features(args, fs, t, "sift", cfg)
            per = {}
            for name, img, T in copies:
                fb = copy_features(args, fs, t, name, img, "sift", cfg)
                per[name] = public(score_matches(fa, fb, T, args.ratio, args.tol))
            cache[cfg] = {"per": per, "n_kp": len(fa[0]),
                          "total_correct": int(sum(r["n_correct"] for r in per.values())),
                          "mean_precision": float(np.mean([r["precision"] for r in per.values()]))}
        res = cache[cfg]
        for name in names:
            w.add_row(phase=phase, version=label, improvement=improvement, flags=cfg.describe(), copy=name,
                      **res["per"][name])
        return res

    # ── step phase ──
    current = LECTURE
    base = evaluate(current, "lecture", "baseline")
    steps = [{"step": 0, "improvement": "lecture", "tried": "lecture", "kept": True, "motivation": "",
              "total_correct": base["total_correct"], "mean_precision": base["mean_precision"],
              "delta_correct": 0, "delta_precision": 0.0, **{n: base["per"][n]["n_correct"] for n in names}}]
    prev = base
    for k, name in enumerate(_order(args), 1):
        cand = current.with_flags(**changes[name])
        if cand == current:
            continue
        note = name
        if name.startswith("norm_") and current.norm != "l2":
            note = f"{name} (instead of norm_{current.norm})"
        res = evaluate(cand, f"+{note}", "step", name)
        kept = _helps(res, prev)
        steps.append({"step": k, "improvement": name, "tried": note, "kept": kept, "motivation": MOTIVATION[name],
                      "total_correct": res["total_correct"], "mean_precision": res["mean_precision"],
                      "delta_correct": res["total_correct"] - prev["total_correct"],
                      "delta_precision": res["mean_precision"] - prev["mean_precision"],
                      **{n: res["per"][n]["n_correct"] for n in names}})
        if kept:
            current, prev = cand, res
    final = current
    final_res = evaluate(final, "final", "final")

    # ── leave-one-out phase ──
    loo = []
    for name in final.active():
        off = final.with_flags(**improvement_off(name))
        res = evaluate(off, f"final - {name}", "leave_one_out", name)
        loo.append({"removed": name, "total_correct": res["total_correct"], "mean_precision": res["mean_precision"],
                    "delta_correct": res["total_correct"] - final_res["total_correct"],
                    "delta_precision": res["mean_precision"] - final_res["mean_precision"],
                    **{n: res["per"][n]["n_correct"] - final_res["per"][n]["n_correct"] for n in names}})
    w.save_metrics()
    w.save_csv("table_steps.csv", steps)
    w.save_csv("table_leave_one_out.csv", loo)
    w.save_json("summary.json", {
        "test_frame": t, "ratio": args.ratio, "tol_px": args.tol, "keep_rule": {"gain": KEEP_GAIN, "precision": KEEP_PREC},
        "selected_final": final.describe(), "selected_final_flags": final.__dict__,
        "config_FINAL": FINAL.describe(), "matches_config_FINAL": final == FINAL,
        "lecture": base, "final": final_res, "steps": steps, "leave_one_out": loo})

    _figures(w, steps, loo, names, final)

    # ── console ──
    for s in steps:
        mark = "kept" if s["kept"] else "dropped"
        print(f"  {s['tried']:34s} correct {s['total_correct']:5d} ({s['delta_correct']:+5d})  "
              f"precision {s['mean_precision']:.3f} ({s['delta_precision']:+.3f})  {mark if s['step'] else ''}")
    print(f"  final: {final.describe()}")
    for r in loo:
        print(f"  final - {r['removed']:14s} correct {r['delta_correct']:+5d}  precision {r['delta_precision']:+.3f}")
    if final != FINAL:
        print(f"  note: pipeline/config.py FINAL is '{FINAL.describe()}'; E1b selected '{final.describe()}'. "
              "Update FINAL if E2-E9 should use the selected version.")
    print(f"  -> {w.dir}")


def _figures(w, steps, loo, names, final):
    # 1. the step path: totals after each try, kept (blue) vs dropped (orange)
    fig, axes = ps.figure(11, 3.6, ncols=2)
    x = np.arange(len(steps))
    cols = [ps.SERIES[0] if s["kept"] else ps.SERIES[1] for s in steps]
    labels = [s["tried"] if s["step"] == 0 else "+" + s["tried"] for s in steps]
    b = axes[0].bar(x, [s["total_correct"] for s in steps], 0.65, color=cols)
    ps.bar_labels(axes[0], b, "{:.0f}")
    axes[0].set_title("correct matches, summed over the 6 copies")
    b = axes[1].bar(x, [100 * s["mean_precision"] for s in steps], 0.65, color=cols)
    ps.bar_labels(axes[1], b, "{:.0f}%")
    axes[1].set_title("precision, mean over the 6 copies")
    axes[1].set_ylim(0, 112)
    for ax in axes:
        ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=ps.SERIES[0], label="kept"), Patch(color=ps.SERIES[1], label="dropped (did not help)")],
                   loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, fontsize=8)
    w.save_figure(fig, "e1b_steps")

    # 2. correct matches and precision per copy: lecture, every version tried, final
    per_version = {}
    for r in w.rows:
        if r["phase"] in ("baseline", "step", "final"):
            per_version.setdefault(r["version"], {})[r["copy"]] = r
    ylab = list(per_version)                       # insertion order: lecture, steps, final
    data_c = [[per_version[v][n]["n_correct"] for n in names] for v in ylab]
    data_p = [[100 * per_version[v][n]["precision"] for n in names] for v in ylab]
    fig, axes = ps.figure(12, 0.42 * len(ylab) + 1.6, ncols=2)
    ps.heatmap(axes[0], np.array(data_c, float), ylab, names, fmt="{:.0f}", title="correct matches")
    ps.heatmap(axes[1], np.array(data_p, float), [""] * len(ylab), names, fmt="{:.0f}", title="precision (%)")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
    w.save_figure(fig, "e1b_per_copy")

    # 3. leave-one-out: change when each improvement is removed from the final version
    if loo:
        fig, axes = ps.figure(10, 0.45 * len(loo) + 1.4, ncols=2)
        y = np.arange(len(loo))
        for ax, key, title, scale, fmt in ((axes[0], "delta_correct", "change in correct matches", 1, "{:+.0f}"),
                                           (axes[1], "delta_precision", "change in precision (points)", 100, "{:+.1f}")):
            v = np.array([r[key] * scale for r in loo], float)
            ax.barh(y, v, 0.6, color=ps.SERIES[0])
            ax.axvline(0, color=ps.AXIS, linewidth=1)
            for yy, vv in zip(y, v):
                ax.annotate(fmt.format(vv), (vv, yy), xytext=(4 if vv >= 0 else -4, 0), textcoords="offset points",
                            ha="left" if vv >= 0 else "right", va="center", fontsize=7, color=ps.TEXT2)
            ax.set_yticks(y, [f"- {r['removed']}" for r in loo] if ax is axes[0] else [""] * len(loo))
            ax.invert_yaxis()
            ax.set_title(title)
            lo, hi = min(v.min(), 0), max(v.max(), 0)
            pad = 0.25 * (hi - lo or 1)
            ax.set_xlim(lo - pad, hi + pad)
        fig.suptitle(f"E1b leave-one-out from the final version ({final.describe()})", fontsize=8,
                     color=ps.TEXT2, x=0.99, ha="right")
        w.save_figure(fig, "e1b_leave_one_out")
