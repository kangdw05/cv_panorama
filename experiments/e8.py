"""
E8 Reference frame: first vs. middle — area stretch of the end frames, canvas size.

The same pairwise homographies (pipeline defaults) are chained into the first frame and into the
middle frame. For every frame, pipeline/chain.compute_canvas reports
    area_stretch      area of the frame on the reference plane / its area in pixels
    visible_fraction  part of the frame in front of the reference camera (w > 0); below 1 the frame
                      reaches past 90 deg from the reference, its plane image is unbounded
                      ("diverged") and so is the full canvas
The full canvas size is reported as computed; the rendered panorama is cropped to --canvas-cap-mp
megapixels around the reference frame when it is larger.

Outputs (results/E8/): metrics.csv (reference x frame), table_summary.csv, summary.json, figs/
(area stretch per frame, frame outlines on each reference plane, both panoramas).
"""
import numpy as np

from pipeline import warp_image, blend_images
from . import plotstyle as ps
from .common import start, build_canvas, to_u8

REFS = ("first", "middle")


def run(args):
    w, fs, _ = start(args, "E8", varies="reference frame: first vs middle")
    frames = [fs.load(i) for i in range(len(fs))]
    table, canvases = [], {}
    for ref in REFS:
        st = build_canvas(args, fs, reference=ref)
        cv = st["canvas"]
        r = st["chain"]["reference"]
        canvases[ref] = (cv, r)
        for f in cv.frames:
            w.add_row(reference=ref, ref_index=r, frame=f["frame"], hops=abs(f["frame"] - r),
                      area_stretch=f["area_stretch"], visible_fraction=f["visible_fraction"], diverged=f["diverged"],
                      cond_H=st["chain"]["cond"][f["frame"]])
        x0, y0, x1, y1 = cv.full_bbox
        stretch = [f["area_stretch"] for f in cv.frames]
        table.append({"reference": ref, "ref_index": r,
                      "canvas_full_w": x1 - x0, "canvas_full_h": y1 - y0, "canvas_full_mp": (x1 - x0) * (y1 - y0) / 1e6,
                      "canvas_rendered_w": cv.width, "canvas_rendered_h": cv.height, "capped": cv.capped,
                      "stretch_first_frame": stretch[0], "stretch_last_frame": stretch[-1],
                      "stretch_max": max(stretch), "n_diverged": sum(f["diverged"] for f in cv.frames)})
        size = (cv.width, cv.height)
        print(f"  {ref}: rendering {cv.width} x {cv.height}" + (" (capped)" if cv.capped else ""), flush=True)
        warped = [warp_image(img, st["H_canvas"][i], size) for i, img in enumerate(frames)]
        pano, _, _ = blend_images(warped, size, band="whole")
        w.save_image(f"figs/e8_panorama_{ref}.jpg", to_u8(pano))
        del warped, pano
    w.save_metrics()
    w.save_csv("table_summary.csv", table)
    w.save_json("summary.json", {"table": table, "cap_mp": args.canvas_cap_mp})
    _figures(w, canvases, len(fs))

    for t in table:
        full = "unbounded (a frame reaches past 90 deg)" if not np.isfinite(t["canvas_full_mp"]) else \
            f"{t['canvas_full_w']:.0f} x {t['canvas_full_h']:.0f} ({t['canvas_full_mp']:.1f} MP)"
        print(f"  {t['reference']:6s} (frame {t['ref_index']}): stretch first {t['stretch_first_frame']:.2f}, "
              f"last {t['stretch_last_frame']:.2f}, max {t['stretch_max']:.2f}, diverged {t['n_diverged']}; canvas {full}")
    print(f"  -> {w.dir}")


def _figures(w, canvases, n):
    # 1. area stretch per frame, log scale; diverged frames have no finite stretch
    fig, ax = ps.figure(8, 3.4)
    x = np.arange(n)
    finite = [r["area_stretch"] for r in w.rows if np.isfinite(r["area_stretch"])]
    top = max(finite) * 4 if finite else 10
    for k, ref in enumerate(REFS):
        rows = [r for r in w.rows if r["reference"] == ref]
        v = np.array([r["area_stretch"] for r in rows], float)
        xs = x + (k - 0.5) * 0.38
        ax.bar(xs[np.isfinite(v)], v[np.isfinite(v)], 0.36, color=ps.SERIES[k],
               label=f"{ref} (frame {rows[0]['ref_index']})")
        for xx, vv, r in zip(xs, v, rows):
            if np.isfinite(vv):
                ax.annotate(f"{vv:.2f}", (xx, vv), xytext=(0, 2), textcoords="offset points", ha="center",
                            fontsize=7, color=ps.TEXT2)
            else:
                ax.annotate(f"diverged\n({r['visible_fraction']:.0%} visible)", (xx, top / 2), ha="center",
                            va="center", fontsize=7, color=ps.TEXT2)
    ps.log_y(ax)
    ax.set_ylim(0.5, top)
    ax.set_xticks(x, [f"frame {i}" for i in range(n)])
    ax.set_ylabel("area stretch (log)")
    ax.set_title("E8: area of each frame on the reference plane / its own area")
    ax.legend(fontsize=8, loc="upper center")
    w.save_figure(fig, "e8_area_stretch")

    # 2. frame outlines on each reference plane; a capped (unbounded) canvas gets a second panel
    #    zoomed on the rendered crop, where the small frames near the reference can be read
    panels = []
    for ref in REFS:
        cv, r = canvases[ref]
        panels.append((ref, cv, r, False))
        if cv.capped:
            panels.append((ref, cv, r, True))
    fig, axes = ps.figure(5.2 * len(panels), 4.0, ncols=len(panels))
    for ax, (ref, cv, r, zoom) in zip(np.atleast_1d(axes), panels):
        x0, y0 = -cv.T[0, 2], -cv.T[1, 2]                     # rendered crop in reference-plane pixels
        quads = [(f["frame"], np.array(f["corners"] + [f["corners"][0]])) for f in cv.frames if f["corners"]]
        gone = [f["frame"] for f in cv.frames if f["corners"] is None]
        xs = np.concatenate([q[:, 0] for _, q in quads])
        span = (cv.width if zoom else xs.max() - xs.min()) or 1.0
        for k, q in quads:
            if k == r:
                ax.fill(q[:, 0], q[:, 1], color=ps.BLUES(0.15), zorder=1)
            ax.plot(q[:, 0], q[:, 1], color=ps.SERIES[0], linewidth=1.2, zorder=2)
            if np.ptp(q[:, 0]) > 0.04 * span:                 # label only frames wide enough to read
                ax.annotate(str(k), q[:-1].mean(0), ha="center", va="center", fontsize=9, color=ps.TEXT,
                            annotation_clip=True)
        if cv.capped:
            ax.plot([x0, x0 + cv.width, x0 + cv.width, x0, x0], [y0, y0, y0 + cv.height, y0 + cv.height, y0],
                    color=ps.SERIES[1], linewidth=1, linestyle=(0, (4, 3)), label="rendered crop (cap)")
            if not zoom:
                ax.legend(fontsize=7, loc="lower left")
        if zoom:
            ax.set_xlim(x0, x0 + cv.width)
            ax.set_ylim(y0, y0 + cv.height)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        if zoom:
            title = f"reference: {ref}, zoom on the rendered crop"
        else:
            title = f"reference: {ref} (frame {r})"
            if gone:
                title += f"\nframes {gone} not drawn: past 90 deg, unbounded"
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle("frame outlines on the reference plane (reference pixels); filled = reference frame; "
                 "unlabelled frames are too small to label at this scale", fontsize=8, color=ps.TEXT2)
    w.save_figure(fig, "e8_outlines")
