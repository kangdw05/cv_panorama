"""
E7 Frame interval: every 5 / 15 / 30 / 60 frames — inliers per pair, accumulated error at the last
frame.

Frames are extracted from the Set 1 video (--video1) with the provided script, once per interval:
    python extract_frames.py <video1> -o <e7-dir>/every<N> --every N --long-side <as Set 1>
(an existing folder made the same way is reused; delete it to extract again). --every N keeps the
original frames 0, N, 2N, ..., so the frames at multiples of 60 are kept by every interval. Those
common frames give every run the same reference (the middle common frame) and the same last frame,
and the check points are marked on them once, keyed by original frame number:

    python tools/mark_checkpoints.py --frames <e7-dir>/every60 --out <checkpoints-e7> --src-keys

Two errors at the last frame, both against hand-marked points (never against the matcher):
  last_segment_error_px  the run's chained homography between the last two common frames (60/N
                         pairwise homographies multiplied) on the five hand-marked points of that
                         pair: how much error 60/N hops accumulate over the same 60 frames.
  drift_last_px          where the run's chain (last frame -> reference) puts a 9 x 5 grid of the last
                         frame, compared with the chain of check-point homographies, measured back in
                         the last frame's own pixels (so the stretch of the plane does not inflate it).
                         The check-point chain has its own error (about a pixel per hop); it is the
                         same for every interval.

Outputs (results/E7/): metrics.csv (interval x pair), table_summary.csv, summary.json, figs/.
"""
import os
import subprocess
import sys

import numpy as np

from pipeline import chain_homographies, apply_homography, reprojection_error, homography_from_checkpoints
from pipeline.io_utils import load_frame_set, load_checkpoints
from . import plotstyle as ps
from .common import start, pair_homographies

INTERVALS = (5, 15, 30, 60)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _paths(args):
    parent = os.path.dirname(os.path.normpath(args.set1))
    e7_dir = args.e7_dir or os.path.join(parent, "e7")
    cp = args.checkpoints_e7 or os.path.join(parent, "checkpoints_e7.json")
    return e7_dir, cp


def _extract(args, n, out, long_side):
    """Frames every n of the Set 1 video into `out` (reused when already made the same way)."""
    summ = os.path.join(out, "summary.json")
    if os.path.isfile(summ):
        try:
            fs = load_frame_set(out)
            if fs.summary["selection"]["mode"] == f"every {n}" and \
                    os.path.basename(fs.summary["video"]) == os.path.basename(args.video1):
                return fs
        except (ValueError, FileNotFoundError, KeyError):
            pass
    if not os.path.isfile(args.video1):
        raise SystemExit(f"E7 needs the Set 1 video: {args.video1} not found (--video1)")
    cmd = [sys.executable, os.path.join(ROOT, "extract_frames.py"), args.video1, "-o", out, "--every", str(n)]
    if long_side:
        cmd += ["--long-side", str(long_side)]
    print(f"  extracting every {n} frames -> {out}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"extract_frames.py failed:\n{r.stdout}\n{r.stderr}")
    return load_frame_set(out)


def _gt_to_ref(end, ref, common, Hcp):
    """Check-point chain end -> ref through the common frames; None if a segment is unmarked."""
    G = np.eye(3)
    i, r = common.index(end), common.index(ref)
    while i != r:
        if i > r:
            seg = (common[i - 1], common[i])
            if seg not in Hcp:
                return None
            G = np.linalg.inv(Hcp[seg]) @ G
            i -= 1
        else:
            seg = (common[i], common[i + 1])
            if seg not in Hcp:
                return None
            G = Hcp[seg] @ G
            i += 1
    return G


def _grid(w, h):
    xs, ys = np.meshgrid(np.linspace(0.05 * w, 0.95 * w, 9), np.linspace(0.05 * h, 0.95 * h, 5))
    return np.c_[xs.ravel(), ys.ravel()]


def run(args):
    w, fs1, _ = start(args, "E7", varies="frame interval: every 5 / 15 / 30 / 60 frames")
    e7_dir, cp_path = _paths(args)
    long_side = fs1.summary.get("long_side")
    sets = {n: _extract(args, n, os.path.join(e7_dir, f"every{n}"), long_side) for n in INTERVALS}
    common = sorted(set.intersection(*[set(fs.src_frames) for fs in sets.values()]))
    if len(common) < 2:
        raise SystemExit(f"E7: the runs share only {common}; the video is too short for every 60 frames")
    ref, last, first = common[(len(common) - 1) // 2], common[-1], common[0]
    print(f"  common frames {common}, reference src {ref}, last src {last}")

    # check points on the common frames, keyed by original frame: {(src_a, src_b): (K, 4)}
    cp_src, Hcp = {}, {}
    if os.path.isfile(cp_path):
        fs60 = sets[60]
        for (i, j), pts in load_checkpoints(cp_path, fs60).items():
            cp_src[(fs60.src_frames[i], fs60.src_frames[j])] = pts
        for k, pts in cp_src.items():
            if len(pts) >= 4:
                Hcp[k] = homography_from_checkpoints(pts)
    else:
        print(f"  no E7 check points ({cp_path}): errors will be missing. Mark them with\n"
              f"    python tools/mark_checkpoints.py --frames {os.path.join(e7_dir, 'every60')} "
              f"--out {cp_path} --src-keys")

    table = []
    for n, fs in sets.items():
        row = {"interval": n, "n_frames": len(fs), "n_pairs": len(fs) - 1, "failed": ""}
        try:
            pair_H, pinfo = pair_homographies(args, fs)
        except RuntimeError as e:
            row["failed"] = str(e)
            table.append(row)
            print(f"  every {n}: {e}")
            continue
        for p, info in zip(range(len(fs) - 1), pinfo):
            w.add_row(interval=n, pair=info["pair"], src_a=fs.src_frames[p], src_b=fs.src_frames[p + 1],
                      n_matches=info["n_matches"], n_inliers=info["n_inliers"], inlier_ratio=info["inlier_ratio"])
        inl = np.array([q["n_inliers"] for q in pinfo])
        H_to_ref, _ = chain_homographies(pair_H, fs.index_of_src(ref))
        idx = fs.index_of_src
        row.update(inliers_mean=float(inl.mean()), inliers_median=float(np.median(inl)), inliers_min=int(inl.min()),
                   inlier_ratio_mean=float(np.mean([q["inlier_ratio"] for q in pinfo])),
                   hops_ref_to_last=idx(last) - idx(ref), hops_last_segment=idx(last) - idx(common[-2]))
        seg = (common[-2], last)
        if seg in cp_src:
            H_seg = np.linalg.inv(H_to_ref[idx(last)]) @ H_to_ref[idx(common[-2])]
            row["last_segment_error_px"] = reprojection_error(H_seg, cp_src[seg])[0]
        for name, end in (("drift_last_px", last), ("drift_first_px", first)):
            G = _gt_to_ref(end, ref, common, Hcp) if end != ref else np.eye(3)
            if G is not None and Hcp:
                ew, eh = fs.sizes[idx(end)]
                g = _grid(ew, eh)
                back = apply_homography(np.linalg.inv(G) @ H_to_ref[idx(end)], g)
                row[name] = float(np.linalg.norm(back - g, axis=1).mean())
        table.append(row)
    w.save_metrics()
    w.save_csv("table_summary.csv", table)
    w.save_json("summary.json", {"common_src_frames": common, "reference_src": ref, "last_src": last,
                                 "checkpoints_e7": cp_path if cp_src else None,
                                 "checkpoint_fit_residual_px": {f"src{a}-src{b}": reprojection_error(H, cp_src[(a, b)])[0]
                                                                for (a, b), H in Hcp.items()},
                                 "folders": {n: fs.folder for n, fs in sets.items()}, "table": table})
    _figures(w, table)

    for r in table:
        if r["failed"]:
            continue
        s = f"  every {r['interval']:2d}: {r['n_frames']:3d} frames, inliers mean {r['inliers_mean']:6.1f} (min {r['inliers_min']:4d}), " \
            f"ratio {r['inlier_ratio_mean']:.2f}, hops ref->last {r['hops_ref_to_last']:2d}"
        if "last_segment_error_px" in r:
            s += f", last segment {r['last_segment_error_px']:.2f} px"
        if "drift_last_px" in r:
            s += f", drift at last frame {r['drift_last_px']:.2f} px"
        print(s)
    print(f"  -> {w.dir}")


def _figures(w, table):
    ok = [r for r in table if not r["failed"]]
    if not ok:
        return
    x = np.arange(len(ok))
    labels = [f"every {r['interval']}" for r in ok]

    # 1. inliers of every pair (dots) and their mean (bar), and the inlier ratio
    fig, axes = ps.figure(9, 3.3, ncols=2)
    for k, r in enumerate(ok):
        v = np.array([q["n_inliers"] for q in w.rows if q["interval"] == r["interval"]])
        jit = np.random.default_rng(k).uniform(-0.18, 0.18, len(v))
        axes[0].bar(k, v.mean(), 0.6, color=ps.BLUES(0.25), zorder=1)
        axes[0].scatter(k + jit, v, s=10, color=ps.SERIES[0], zorder=3)
        axes[0].annotate(f"mean {v.mean():.0f}", (k, v.max()), xytext=(0, 5), textcoords="offset points",
                         ha="center", fontsize=7, color=ps.TEXT2)
        q = 100 * np.array([q["inlier_ratio"] for q in w.rows if q["interval"] == r["interval"]])
        axes[1].bar(k, q.mean(), 0.6, color=ps.BLUES(0.25), zorder=1)
        axes[1].scatter(k + jit[:len(q)], q, s=10, color=ps.SERIES[0], zorder=3)
    axes[0].set_title("inliers per pair (dots: pairs, bar: mean)")
    axes[1].set_title("inlier ratio per pair (%)")
    axes[1].set_ylim(0, 105)
    for ax in axes:
        ax.set_xticks(x, [f"{lab}\n{r['n_pairs']} pairs" for lab, r in zip(labels, ok)])
    w.save_figure(fig, "e7_inliers")

    # 2. accumulated error at the last frame
    keys = [("last_segment_error_px", "last 60 frames, on hand-marked points"),
            ("drift_last_px", "last frame vs. check-point chain to the reference")]
    keys = [(k, lab) for k, lab in keys if any(k in r for r in ok)]
    if not keys:
        return
    fig, ax = ps.figure(7, 3.3)
    for s, (key, lab) in enumerate(keys):
        v = [r.get(key, np.nan) for r in ok]
        ax.plot(x, v, "-o", color=ps.SERIES[s], label=lab)
        for xx, vv in zip(x, v):
            if np.isfinite(vv):
                ax.annotate(f"{vv:.2f}", (xx, vv), xytext=(0, -13 if s == 0 else 7), textcoords="offset points",
                            ha="center", fontsize=7, color=ps.TEXT2)
    ax.set_xticks(x, [f"{lab}\n{r['hops_last_segment']} / {r['hops_ref_to_last']} hops" for lab, r in zip(labels, ok)],
                  fontsize=8)
    ax.set_ylabel("error (px)")
    ax.set_ylim(0, 1.2 * max(np.nanmax([r.get(k, np.nan) for r in ok]) for k, _ in keys))
    ax.set_title("E7: accumulated error at the last frame")
    ax.legend(fontsize=8)
    ax.set_xlabel("hops = pairwise homographies multiplied (last 60 frames / reference to last frame)",
                  fontsize=7, color=ps.TEXT2)
    w.save_figure(fig, "e7_accumulated_error")
