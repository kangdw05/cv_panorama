"""
Shared pieces of the experiment runners: loading the data, cached features, matched points for a
pair, and drawings. Every experiment uses these so that, apart from the setting it varies, all
experiments run the same pipeline with the same parameters (README lists the defaults).
"""
import hashlib
import os

import numpy as np
import cv2

from pipeline import (Keypoints, describe_sift, detect, match_features, unique_matches,
                      estimate_homography_ransac, chain_homographies, compute_canvas)
from pipeline.config import PRESETS
from pipeline.io_utils import ResultWriter, load_checkpoints, load_frame_set, to_gray


# ──────────────────────────────────────────────────────────────────────────────
# Setup
# ──────────────────────────────────────────────────────────────────────────────

def config_of(args, **extra):
    """The arguments every experiment records in config.json."""
    keys = ("set1", "set2", "video1", "checkpoints", "seed", "sift", "ratio", "tau", "iters", "runs",
            "tau_eval", "reference", "canvas_cap_mp", "cross_check", "test_frame", "tol", "tol_adjacent",
            "e1b_order", "e7_dir", "checkpoints_e7", "band")
    cfg = {k: getattr(args, k.replace("-", "_"), None) for k in keys}
    cfg.update(extra)
    return cfg


def start(args, exp, **extra):
    """ResultWriter for results/<exp>/ and the Set 1 frames with their check points (if present)."""
    writer = ResultWriter(args.out, exp, config_of(args, **extra))
    fs = load_frame_set(args.set1)
    cps = {}
    if args.checkpoints and os.path.isfile(args.checkpoints):
        cps = load_checkpoints(args.checkpoints, fs)
    else:
        print(f"  no check points ({args.checkpoints}): reprojection errors will be missing")
    return writer, fs, cps


def sift_config(args):
    return PRESETS[args.sift]


def adjacent_pairs(fs):
    return [(i, i + 1) for i in range(len(fs) - 1)]


# ──────────────────────────────────────────────────────────────────────────────
# Features with an on-disk cache (key: file content + detector + settings)
# ──────────────────────────────────────────────────────────────────────────────

def _cache_key(path, method, cfg, extra=""):
    st = os.stat(path)
    h = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{method}|{cfg!r}|{extra}".encode())
    return h.hexdigest()[:20]


def features_for_image(gray, method, cfg):
    """Detect + describe one grayscale image (no cache)."""
    if method == "harris":
        return describe_sift(gray, detect(gray, "harris"), cfg)
    kp, ss = detect(gray, "sift", cfg=cfg, return_scale_space=True)
    return describe_sift(gray, kp, cfg, scale_space=ss)


def frame_features(args, fs, i, method="sift", cfg=None):
    """(Keypoints, descriptors) of saved frame i, computed once and cached in args.cache."""
    cfg = cfg if cfg is not None else sift_config(args)
    path = fs.path(i)
    os.makedirs(args.cache, exist_ok=True)
    cpath = os.path.join(args.cache, _cache_key(path, method, cfg) + ".npz")
    if os.path.isfile(cpath):
        z = np.load(cpath)
        kp = Keypoints(**{f: z[f] for f in Keypoints.__dataclass_fields__})
        return kp, z["desc"]
    kp, desc = features_for_image(fs.load(i, gray=True), method, cfg)
    np.savez(cpath, desc=desc, **{f: getattr(kp, f) for f in Keypoints.__dataclass_fields__})
    return kp, desc


def pair_points(args, fs, i, j, ratio="default", method="sift", cfg=None, dedupe=True):
    """Matched points of frames i and j. Returns dict: src, dst (K, 2), n_raw (before removing
    repeated point pairs), ratio values d1/d2 of the kept matches."""
    ratio = args.ratio if ratio == "default" else ratio
    ka, da = frame_features(args, fs, i, method, cfg)
    kb, db = frame_features(args, fs, j, method, cfg)
    m, info = match_features(da, db, ratio, return_info=True)
    n_raw = len(m)
    r = info["ratio"]
    if dedupe:
        m, keep = unique_matches(ka.xy, kb.xy, m, return_index=True)
        r = r[keep]
    return {"src": ka.xy[m[:, 0]], "dst": kb.xy[m[:, 1]], "n_raw": n_raw, "ratio": r,
            "n_kp": (len(ka), len(kb))}


# ──────────────────────────────────────────────────────────────────────────────
# Pairwise homographies -> chaining -> canvas (the panorama pipeline up to warping)
# ──────────────────────────────────────────────────────────────────────────────

def pair_homographies(args, fs):
    """H_{i->i+1} for every adjacent pair: ratio test, RANSAC (normalized DLT) and refit on all
    inliers, with the pipeline defaults (--ratio, --iters, --tau, --seed)."""
    Hs, info = [], []
    for i in range(len(fs) - 1):
        pts = pair_points(args, fs, i, i + 1)
        if len(pts["src"]) < 4:
            raise RuntimeError(f"pair {i}-{i + 1}: only {len(pts['src'])} matches, cannot estimate a homography")
        H, inl, inf = estimate_homography_ransac(pts["src"], pts["dst"], n_iter=args.iters, tau=args.tau,
                                                 refit=True, normalize=True, seed=args.seed)
        Hs.append(H)
        info.append({"pair": f"{i}-{i + 1}", "n_matches": len(pts["src"]), "n_inliers": int(inf["n_inliers"]),
                     "inlier_ratio": float(inf["inlier_ratio"])})
    return Hs, info


def build_canvas(args, fs, reference=None):
    """Pairwise H -> H_{i->ref} -> canvas. Returns a dict with pair_H, pairs (inlier counts),
    H_to_ref, chain info, the Canvas and H_canvas (frame -> canvas pixel) for warp_image."""
    pair_H, pairs = pair_homographies(args, fs)
    H_to_ref, chain = chain_homographies(pair_H, reference if reference is not None else args.reference)
    canvas = compute_canvas(H_to_ref, fs.sizes, ref=chain["reference"], cap_mp=args.canvas_cap_mp)
    return {"pair_H": pair_H, "pairs": pairs, "H_to_ref": H_to_ref, "chain": chain, "canvas": canvas,
            "H_canvas": canvas.H_to_canvas(H_to_ref)}


def to_u8(img):
    """Float image in 0..255 (warp / blend output of uint8 frames) -> uint8."""
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def paste(tile_mask, x0, y0, canvas_size):
    """A tile's (h, w) mask placed on a full canvas of canvas_size = (w, h)."""
    out = np.zeros((canvas_size[1], canvas_size[0]), bool)
    th, tw = tile_mask.shape
    out[y0:y0 + th, x0:x0 + tw] = tile_mask
    return out


def seam_centre(warped, k, size):
    """Canvas point at the middle of the overlap where frame k meets frames 0..k-1."""
    before = np.zeros((size[1], size[0]), bool)
    for wp in warped[:k]:
        before |= paste(wp.filled, wp.x0, wp.y0, size)
    ov = before & paste(warped[k].filled, warped[k].x0, warped[k].y0, size)
    ys, xs = np.nonzero(ov)
    if not len(ys):
        return None
    cy = int(np.median(ys))
    row = xs[ys == cy]
    return int((row.min() + row.max()) / 2), cy


# ──────────────────────────────────────────────────────────────────────────────
# Test pairs with a known answer (E1a, E1b): test_pairs.py, used unmodified
# ──────────────────────────────────────────────────────────────────────────────

def test_frame_index(args, fs):
    """The frame the downscaled / rotated copies are made from (default: the middle frame)."""
    i = len(fs) // 2 if args.test_frame is None else args.test_frame
    if not 0 <= i < len(fs):
        raise SystemExit(f"--test-frame {i}: Set 1 has frames 0..{len(fs) - 1}")
    return i


def test_copies(gray, factors=None, angles=None):
    """[(name, copy, T)] from test_pairs.py: T maps the original frame onto the copy."""
    import test_pairs as tp
    out = [(f"down {f:g}x", *tp.downscaled_copy(gray, f)) for f in (tp.FACTORS if factors is None else factors)]
    out += [(f"rot {a:g}deg", *tp.rotated_copy(gray, a)) for a in (tp.ANGLES if angles is None else angles)]
    return out


def copy_features(args, fs, i, name, img, method, cfg):
    """Features of a test copy `name` of frame i (cached like frame_features)."""
    path = fs.path(i)
    os.makedirs(args.cache, exist_ok=True)
    cpath = os.path.join(args.cache, _cache_key(path, method, cfg, extra=name) + ".npz")
    if os.path.isfile(cpath):
        z = np.load(cpath)
        return Keypoints(**{f: z[f] for f in Keypoints.__dataclass_fields__}), z["desc"]
    kp, desc = features_for_image(img, method, cfg)
    np.savez(cpath, desc=desc, **{f: getattr(kp, f) for f in Keypoints.__dataclass_fields__})
    return kp, desc


def score_matches(feat_a, feat_b, T, ratio, tol):
    """Match two feature sets and score them against a known transform T (a -> b) with
    test_pairs.correct_matches. Repeated point pairs (one point described at two orientations,
    multi_orient) are removed before scoring, so the counts are not inflated; the raw counts are
    kept for reference."""
    import test_pairs as tp
    (ka, da), (kb, db) = feat_a, feat_b
    m = match_features(da, db, ratio)
    ok_raw = tp.correct_matches(ka.xy, kb.xy, m, T, tol=tol)
    mu = unique_matches(ka.xy, kb.xy, m)
    ok = tp.correct_matches(ka.xy, kb.xy, mu, T, tol=tol)
    return {"n_kp_a": len(ka), "n_kp_b": len(kb), "n_matches_raw": len(m), "n_correct_raw": int(ok_raw.sum()),
            "n_matches": len(mu), "n_correct": int(ok.sum()),
            "precision": float(ok.mean()) if len(ok) else 0.0,
            "_matches": mu, "_ok": ok}


def public(row):
    """A result dict without the arrays kept for drawing (keys starting with '_')."""
    return {k: v for k, v in row.items() if not k.startswith("_")}


def spread(points, width, height):
    """How widely the points cover the frame: std of x and y over the frame size (0..~0.3)."""
    if len(points) < 2:
        return 0.0, 0.0
    return float(points[:, 0].std() / width), float(points[:, 1].std() / height)


# ──────────────────────────────────────────────────────────────────────────────
# Drawings
# ──────────────────────────────────────────────────────────────────────────────

def draw_matches(img_a, img_b, src, dst, inliers=None, max_lines=300, seed=0):
    """Side by side; inliers in blue, outliers in orange (thin lines), subsampled."""
    h = max(img_a.shape[0], img_b.shape[0])
    canvas = np.zeros((h, img_a.shape[1] + img_b.shape[1], 3), np.uint8)
    canvas[:img_a.shape[0], :img_a.shape[1]] = img_a
    canvas[:img_b.shape[0], img_a.shape[1]:] = img_b
    idx = np.arange(len(src))
    if len(idx) > max_lines:
        idx = np.random.default_rng(seed).choice(idx, max_lines, replace=False)
    inl = np.ones(len(src), bool) if inliers is None else inliers
    for k in idx[np.argsort(inl[idx])]:                  # outliers first, inliers on top
        col = (224, 125, 37) if inl[k] else (48, 114, 244)   # BGR of #257de0 / #f47230
        p = (int(round(src[k, 0])), int(round(src[k, 1])))
        q = (int(round(dst[k, 0])) + img_a.shape[1], int(round(dst[k, 1])))
        cv2.line(canvas, p, q, col, 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 3, col, 1, cv2.LINE_AA)
        cv2.circle(canvas, q, 3, col, 1, cv2.LINE_AA)
    return canvas


def draw_checkpoints(img_b, marked, projected, labels):
    """Hand-marked points of the second frame (white rings) and where each homography in
    `projected` (list of (K, 2) arrays) sends the first frame's points (coloured crosses)."""
    out = img_b.copy()
    colors = [(224, 125, 37), (48, 114, 244), (148, 184, 0), (0, 166, 242)]
    for p in marked:
        cv2.circle(out, (int(round(p[0])), int(round(p[1]))), 9, (255, 255, 255), 2, cv2.LINE_AA)
    for k, pts in enumerate(projected):
        for p in pts:
            if np.all(np.isfinite(p)):
                cv2.drawMarker(out, (int(round(p[0])), int(round(p[1]))), colors[k % 4], cv2.MARKER_CROSS, 14, 2)
    return add_legend(out, [(colors[k % 4] if k < len(projected) else None, lab) for k, lab in enumerate(labels)])


def add_legend(img, items):
    """White strip under the image: a colour swatch (or a ring for None) and gray text per item."""
    row = 30
    strip = np.full((row * len(items) + 8, img.shape[1], 3), 255, np.uint8)
    for k, (col, text) in enumerate(items):
        cy = 4 + row * k + row // 2
        if col is None:
            cv2.circle(strip, (22, cy), 9, (120, 120, 120), 2, cv2.LINE_AA)
        else:
            cv2.drawMarker(strip, (22, cy), col, cv2.MARKER_CROSS, 16, 3)
        cv2.putText(strip, text, (44, cy + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 1, cv2.LINE_AA)
    return np.vstack([img, strip])


def gray(img):
    return to_gray(img)
