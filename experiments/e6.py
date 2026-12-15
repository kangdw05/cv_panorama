"""
E6 Blending: alpha * I1 + (1 - alpha) * I2 with alpha falling linearly from 1 to 0 across a band
centred at the middle of the overlap (per row), for band widths 0 (hard seam), 10, 50, 200 px and
the whole overlap — seam visibility and ghosting.

All bands blend the same inverse + bilinear warps (pipeline defaults). Per seam (frame k joining
the panorama of frames 0..k-1), pipeline/blend.py measures
    seam_jump   mean |d/dx of the result - mean of d/dx of the two inputs| at the seam column:
                a step in brightness at the seam (visible seam) raises it
    ghosting    mean of 4 alpha (1 - alpha) |I1 - gain * I2| over the overlap: the two frames
                disagree after removing their exposure difference (gain) and both are visible
A band wider than a row's overlap is clipped to it (band_used_median is reported).

Outputs (results/E6/): metrics.csv (seam x band), table_summary.csv, summary.json, figs/
(panorama per band, crops of one seam for every band, metrics vs band).
"""
import numpy as np
import cv2

from pipeline import warp_image, blend_images
from . import plotstyle as ps
from .common import start, build_canvas, to_u8, seam_centre

BANDS = [0, 10, 50, 200, "whole"]


def _name(b):
    return "whole" if b == "whole" else f"{b} px"


def run(args):
    w, fs, _ = start(args, "E6", varies="blending band: 0 / 10 / 50 / 200 px / whole overlap")
    st = build_canvas(args, fs)
    cv = st["canvas"]
    size = (cv.width, cv.height)
    warped = [warp_image(fs.load(i), st["H_canvas"][i], size) for i in range(len(fs))]
    print(f"  canvas {cv.width} x {cv.height}, reference frame {st['chain']['reference']}")

    panos = {}
    for b in BANDS:
        pano, covered, info = blend_images(warped, size, band=b)
        panos[b] = to_u8(pano)
        for s in info:
            w.add_row(band=_name(b), seam=f"{s['frame'] - 1}|{s['frame']}", frame=s["frame"],
                      overlap_px=s["overlap_px"], overlap_width_median=s["overlap_width_median"],
                      band_used_median=s["band_used_median"], seam_jump=s["seam_jump"], ghosting=s["ghosting"],
                      gain=s["gain"], mean_abs_diff=s["mean_abs_diff"])
        w.save_image(f"figs/e6_panorama_band_{_name(b).replace(' ', '')}.jpg", panos[b])
    w.save_metrics()

    table = []
    for b in BANDS:
        rs = [r for r in w.rows if r["band"] == _name(b)]
        table.append({"band": _name(b), "n_seams": len(rs),
                      "seam_jump_mean": float(np.nanmean([r["seam_jump"] for r in rs])),
                      "ghosting_mean": float(np.mean([r["ghosting"] for r in rs])),
                      "band_used_median": float(np.median([r["band_used_median"] for r in rs])),
                      "overlap_width_median": float(np.median([r["overlap_width_median"] for r in rs]))})
    w.save_csv("table_summary.csv", table)
    w.save_json("summary.json", {"canvas": [cv.width, cv.height], "reference": st["chain"]["reference"],
                                 "pairs": st["pairs"], "table": table})

    _figures(w, warped, panos, size)

    for t in table:
        print(f"  band {t['band']:>6s}: seam jump {t['seam_jump_mean']:6.3f}, ghosting {t['ghosting_mean']:6.3f}"
              f"  (band used {t['band_used_median']:.0f} of overlap {t['overlap_width_median']:.0f} px)")
    print(f"  -> {w.dir}")


def _figures(w, warped, panos, size):
    # 1. seam jump and ghosting vs band, mean over seams (each seam as a light line behind)
    seams = sorted({r["seam"] for r in w.rows})
    fig, axes = ps.figure(9, 3.2, ncols=2)
    x = np.arange(len(BANDS))
    for ax, key, title in ((axes[0], "seam_jump", "seam visibility (seam jump)"),
                           (axes[1], "ghosting", "ghosting (gain-compensated difference)")):
        for s in seams:
            v = [next(r[key] for r in w.rows if r["seam"] == s and r["band"] == _name(b)) for b in BANDS]
            ax.plot(x, v, color=ps.GRID, linewidth=1.2, zorder=1)
        m = [np.nanmean([r[key] for r in w.rows if r["band"] == _name(b)]) for b in BANDS]
        ax.plot(x, m, "-o", color=ps.SERIES[0], zorder=3)
        for xx, mm in zip(x, m):
            ax.annotate(f"{mm:.2f}", (xx, mm), xytext=(0, 7), textcoords="offset points", ha="center",
                        fontsize=7, color=ps.TEXT2)
        ax.set_xticks(x, [_name(b) for b in BANDS])
        ax.set_xlabel("band width")
        ax.set_ylabel("gray levels (0-255)")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
    fig.suptitle(f"E6: mean over {len(seams)} seams (blue); gray lines = each seam", fontsize=8, color=ps.TEXT2,
                 x=0.99, ha="right")
    w.save_figure(fig, "e6_metrics_vs_band")

    # 2. one seam (the one with the most ghosting at the whole band) for every band
    whole = [r for r in w.rows if r["band"] == "whole"]
    if not whole:
        return
    k = max(whole, key=lambda r: r["ghosting"])["frame"]
    c = seam_centre(warped, k, size)
    if c is None:
        return
    cw, ch = 360, 240
    x0 = int(np.clip(c[0] - cw // 2, 0, max(size[0] - cw, 0)))
    y0 = int(np.clip(c[1] - ch // 2, 0, max(size[1] - ch, 0)))
    fig, axes = ps.figure(13, 2.6, ncols=len(BANDS))
    for a, b in zip(axes, BANDS):
        crop = panos[b][y0:y0 + ch, x0:x0 + cw]
        a.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), interpolation="nearest")
        a.axvline(c[0] - x0, color="white", linewidth=0.6, linestyle=(0, (3, 3)))
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        r = next(r for r in w.rows if r["band"] == _name(b) and r["frame"] == k)
        a.set_title(f"{_name(b)}\njump {r['seam_jump']:.2f}, ghost {r['ghosting']:.2f}", fontsize=8)
    fig.suptitle(f"seam {k - 1}|{k}, {cw} x {ch} canvas px around the middle of the overlap "
                 "(dashed: seam centre in the middle row)", fontsize=8, color=ps.TEXT2)
    w.save_figure(fig, "e6_seam_crops")
