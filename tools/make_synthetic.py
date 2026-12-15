#!/usr/bin/env python3
"""
make_synthetic.py — TEST DATA ONLY. Renders fake smartphone videos with a known geometry, so the
experiment code can be run and checked before the real videos exist. Nothing produced here may
appear in the report as an experimental result (Section 2.3 asks for your own data).

    python tools/make_synthetic.py videos --out data_synth
        set1.mp4  camera turning in place (72 deg at 8.5 deg/s) inside a textured cylinder
        set2.mp4  camera walking 2.5 m sideways past a box 0.8 m away, background 6 m away
        set1_meta.json  intrinsics and the yaw of every video frame

    python extract_frames.py data_synth/set1.mp4 -o data_synth/set1_frames
    python tools/make_synthetic.py checkpoints --out data_synth --frames data_synth/set1_frames
        checkpoints_set1.json  five exact correspondences per adjacent pair (computed from the
                               known rotation, where a person would click them by hand)

OpenCV's remap / VideoWriter are used to MAKE the test video; they are not part of the pipeline.
"""
import argparse
import json
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.io_utils import load_frame_set, save_json   # noqa: E402

W, H, FPS = 1920, 1080, 30
HFOV = 70.0
F = (W / 2) / np.tan(np.radians(HFOV / 2))
K = np.array([[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1.0]])


def yaw(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def texture(w, h, seed, sky=0.0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 115, np.uint8)
    for _ in range(int(w * h / 900)):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        col = tuple(int(c) for c in rng.integers(25, 230, 3))
        if rng.random() < 0.6:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(8, 80)), y + int(rng.integers(8, 80))), col, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(4, 35)), col, -1)
    if sky > 0:                                   # smooth, almost featureless band at the top
        n = int(sky * h)
        grad = np.linspace(225, 180, n)[:, None, None] * np.array([1.0, 0.95, 0.85])[None, None, :]
        img[:n] = grad.astype(np.uint8)
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def render_rotation(path, meta_path, sweep=72.0, speed=8.5, seed=0):
    n = int(round(sweep / speed * FPS)) + 1
    yaws = np.linspace(-sweep / 2, sweep / 2, n)
    fw = F                                           # cylinder resolution = camera focal length
    phi_max = np.radians(sweep / 2 + HFOV / 2 + 5)
    tw, th = int(2 * phi_max * fw), int(1.1 * H / np.cos(np.radians(HFOV / 2)))
    tex = texture(tw, th, seed, sky=0.18)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = np.stack([xx, yy, np.ones_like(xx)], -1) @ np.linalg.inv(K).T
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rng = np.random.default_rng(seed + 1)
    for t, a in enumerate(yaws):
        d = rays @ yaw(a).T
        phi = np.arctan2(d[..., 0], d[..., 2])
        hgt = d[..., 1] / np.hypot(d[..., 0], d[..., 2])
        mx = ((phi + phi_max) * fw).astype(np.float32)
        my = (hgt * fw + th / 2).astype(np.float32)
        frame = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        gain = 1.0 + 0.03 * np.sin(t / 40.0)          # slight exposure drift
        frame = np.clip(frame * gain + rng.normal(0, 2.0, frame.shape), 0, 255).astype(np.uint8)
        vw.write(np.ascontiguousarray(frame))
    vw.release()
    save_json(meta_path, {"note": "synthetic TEST data", "K": K, "width": W, "height": H,
                          "yaw_deg": yaws, "fps": FPS})
    print(f"{path}: {n} frames, sweep {sweep} deg")


def render_parallax(path, walk=2.5, seconds=8.0, seed=2):
    n = int(seconds * FPS)
    z_bg, z_fg = 6.0, 0.8
    box = (1.0, 1.6, -0.35, 0.45)                     # x0, x1, y0, y1 in metres (y down)
    ppm_bg, ppm_fg = 160.0, 600.0                     # texture pixels per metre
    bg = texture(int((walk + 2 * z_bg) * ppm_bg), int(2 * z_bg * 0.6 * ppm_bg), seed, sky=0.2)
    fg = texture(int((box[1] - box[0]) * ppm_fg), int((box[3] - box[2]) * ppm_fg), seed + 7)
    fg = cv2.addWeighted(fg, 0.7, np.full_like(fg, (40, 90, 200)), 0.3, 0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dx = (xx - K[0, 2]) / F
    dy = (yy - K[1, 2]) / F
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rng = np.random.default_rng(seed + 1)
    for t in range(n):
        tx = walk * t / (n - 1)
        Xb, Yb = tx + z_bg * dx, z_bg * dy
        frame = cv2.remap(bg, ((Xb + z_bg) * ppm_bg).astype(np.float32),
                          ((Yb + z_bg * 0.6) * ppm_bg).astype(np.float32), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)
        Xf, Yf = tx + z_fg * dx, z_fg * dy
        on = (Xf >= box[0]) & (Xf <= box[1]) & (Yf >= box[2]) & (Yf <= box[3])
        f2 = cv2.remap(fg, ((Xf - box[0]) * ppm_fg).astype(np.float32),
                       ((Yf - box[2]) * ppm_fg).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        frame[on] = f2[on]
        frame = np.clip(frame + rng.normal(0, 2.0, frame.shape), 0, 255).astype(np.uint8)
        vw.write(np.ascontiguousarray(frame))
    vw.release()
    print(f"{path}: {n} frames, walk {walk} m, box at {z_fg} m, background at {z_bg} m")


def make_checkpoints(out, frames_dir, meta_path, name="checkpoints_set1.json", src_keys=False):
    """Exact correspondences for each adjacent pair of an extraction (TEST ONLY)."""
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    Kv, yaws = np.array(meta["K"]), np.array(meta["yaw_deg"])
    fs = load_frame_set(frames_dir)
    w, h = fs.sizes[0]
    s = w / meta["width"]
    S = np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1.0]])   # cv2.resize alignment
    Ks = S @ Kv
    out_pts = {}
    gx, gy = np.meshgrid(np.linspace(0.05, 0.95, 19) * (w - 1), np.linspace(0.08, 0.92, 9) * (h - 1))
    cand = np.c_[gx.ravel(), gy.ravel()]
    for i in range(len(fs) - 1):
        a, b = fs.src_frames[i], fs.src_frames[i + 1]
        Hij = Ks @ yaw(yaws[b]).T @ yaw(yaws[a]) @ np.linalg.inv(Ks)
        q = np.c_[cand, np.ones(len(cand))] @ Hij.T
        q = q[:, :2] / q[:, 2:]
        ok = (q[:, 0] > 10) & (q[:, 0] < w - 10) & (q[:, 1] > 10) & (q[:, 1] < h - 10)
        p, q = cand[ok], q[ok]
        if len(p) < 5:
            continue
        c = p.mean(0)                                 # four spread points and the centre
        pick = [np.argmin(np.hypot(*(p - c).T))]
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            pick.append(int(np.argmax(sx * (p[:, 0] - c[0]) + sy * (p[:, 1] - c[1]))))
        key = f"src{a}-src{b}" if src_keys else f"{i}-{i + 1}"
        out_pts[key] = [[round(float(p[k, 0]), 2), round(float(p[k, 1]), 2),
                         round(float(q[k, 0]), 2), round(float(q[k, 1]), 2)] for k in pick]
    save_json(os.path.join(out, name), out_pts)
    print(f"{os.path.join(out, name)}: {len(out_pts)} pairs (TEST DATA, not hand-marked)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["videos", "checkpoints"])
    p.add_argument("--out", default="data_synth")
    p.add_argument("--frames", default=None, help="frame folder (for checkpoints)")
    p.add_argument("--name", default="checkpoints_set1.json")
    p.add_argument("--src-keys", action="store_true", help="key pairs by original frame numbers (E7)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.what == "videos":
        render_rotation(os.path.join(a.out, "set1.mp4"), os.path.join(a.out, "set1_meta.json"))
        render_parallax(os.path.join(a.out, "set2.mp4"))
    else:
        make_checkpoints(a.out, a.frames or os.path.join(a.out, "set1_frames"),
                         os.path.join(a.out, "set1_meta.json"), a.name, a.src_keys)


if __name__ == "__main__":
    main()
