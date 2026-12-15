"""
Step 4 — homography: estimate_homography_ransac (DLT inside RANSAC).

Convention: H maps a point of the FIRST image to the SECOND, x' ~ H x, matching the check-point
file where (x, y) is in frame i and (x', y') in frame i+1. Errors are measured in the second
image: e = || pi(H x) - x' || in pixels (pi = divide by the third coordinate).

E3 switches:  refit      the 4-point model of the best sample vs. a DLT refit on all its inliers
              normalize  Hartley normalization of the coordinates before building A, or not
E4 switches:  n_iter, tau, seed (one seed per run, so 10 runs give a variance)
"""
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Direct linear transform
# ──────────────────────────────────────────────────────────────────────────────

def normalization_transform(pts):
    """Hartley normalization (Hartley 1997; Hartley & Zisserman, Alg. 4.2): the similarity T that
    moves the centroid to the origin and makes the mean distance from it sqrt(2).
    pts (..., N, 2) -> T (..., 3, 3)."""
    pts = np.asarray(pts, dtype=np.float64)
    c = pts.mean(axis=-2)                                           # (..., 2)
    d = np.linalg.norm(pts - c[..., None, :], axis=-1).mean(axis=-1)  # (...,)
    s = np.sqrt(2.0) / np.maximum(d, 1e-12)
    T = np.zeros(pts.shape[:-2] + (3, 3))
    T[..., 0, 0] = T[..., 1, 1] = s
    T[..., 0, 2] = -s * c[..., 0]
    T[..., 1, 2] = -s * c[..., 1]
    T[..., 2, 2] = 1.0
    return T


def _apply(T, pts):
    """Apply 3x3 transforms (..., 3, 3) to points (..., N, 2)."""
    p = pts @ np.swapaxes(T[..., :2, :2], -1, -2) + T[..., None, :2, 2]
    w = pts @ T[..., 2, :2, None] + T[..., None, 2:3, 2]
    return p / w


def _scale_h(H):
    """Fix the free scale of H: h33 = 1 when it is not near 0, otherwise unit Frobenius norm."""
    h33 = H[..., 2:3, 2:3]
    fro = np.linalg.norm(H, axis=(-2, -1), keepdims=True)
    use = np.abs(h33) > 1e-8 * fro
    return np.where(use, H / np.where(use, h33, 1.0), H / np.maximum(fro, 1e-300))


def dlt_homography(src, dst, normalize=True):
    """Homography from N >= 4 correspondences by the DLT: stack two rows of A per point and take h
    as the right singular vector of the smallest singular value, i.e. the least-squares solution
    of A h = 0 with |h| = 1 (exact for N = 4 points in general position).

    src, dst  (..., N, 2) arrays: batched over the leading axes (RANSAC passes many 4-point
              samples at once)
    normalize Hartley normalization first, then H = T_dst^-1 H_hat T_src

    For each pair (x, y) -> (x', y'):
        [ -x  -y  -1   0   0   0   x'x  x'y  x' ]
        [  0   0   0  -x  -y  -1   y'x  y'y  y' ]  h = 0
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.shape[-1] != 2 or src.shape[-2] < 4:
        raise ValueError("dlt_homography needs matching (..., N, 2) arrays with N >= 4")
    if normalize:
        Ts, Td = normalization_transform(src), normalization_transform(dst)
        s, d = _apply(Ts, src), _apply(Td, dst)
    else:
        s, d = src, dst
    x, y, xp, yp = s[..., 0], s[..., 1], d[..., 0], d[..., 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    r1 = np.stack([-x, -y, -o, z, z, z, xp * x, xp * y, xp], axis=-1)
    r2 = np.stack([z, z, z, -x, -y, -o, yp * x, yp * y, yp], axis=-1)
    A = np.concatenate([r1, r2], axis=-2)                 # (..., 2N, 9)
    _, _, vt = np.linalg.svd(A, full_matrices=True)
    H = vt[..., -1, :].reshape(src.shape[:-2] + (3, 3))
    if normalize:
        H = np.linalg.inv(Td) @ H @ Ts
    return _scale_h(H)


def apply_homography(H, pts):
    """Map (N, 2) points by H. Points sent to infinity (third coordinate ~ 0) come back as inf."""
    pts = np.asarray(pts, dtype=np.float64)
    q = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, dtype=np.float64).T
    w = q[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:, :2] / w
    out[np.abs(w[:, 0]) < 1e-12] = np.inf
    return out


def transfer_error(H, src, dst):
    """|| pi(H src) - dst || per point, in pixels of the second image. Batched over H (..., 3, 3)."""
    H = np.asarray(H, dtype=np.float64)
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    hom = np.c_[src, np.ones(len(src))]                    # (N, 3)
    q = hom @ np.swapaxes(H, -1, -2)                       # (..., N, 3)
    w = q[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.hypot(q[..., 0] / w - dst[:, 0], q[..., 1] / w - dst[:, 1])
    return np.where(np.isfinite(e) & (np.abs(w) > 1e-12), e, np.inf)


# ──────────────────────────────────────────────────────────────────────────────
# RANSAC
# ──────────────────────────────────────────────────────────────────────────────

def iterations_needed(inlier_ratio, p=0.99, s=4):
    """Samples needed so that, with probability p, at least one of s points is all inliers:
    N = log(1 - p) / log(1 - w^s)."""
    w = float(inlier_ratio)
    if w <= 0:
        return np.inf
    if w >= 1:
        return 1
    ws = w ** s
    if ws < 1e-300:
        return np.inf
    return int(np.ceil(np.log(1 - p) / np.log1p(-ws)))


def _degenerate(sample_pts):
    """True for 4-point samples (k, 4, 2) with three points (nearly) on a line: such a sample does
    not fix a homography. Tests the area of every triangle against the sample's size."""
    a, b, c, d = (sample_pts[:, i] for i in range(4))
    def area(p, q, r):
        return 0.5 * np.abs((q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0]))
    spread = np.ptp(sample_pts.reshape(len(sample_pts), -1, 2), axis=1).max(axis=1)
    min_area = np.minimum.reduce([area(a, b, c), area(a, b, d), area(a, c, d), area(b, c, d)])
    return min_area < 1e-3 * np.maximum(spread, 1e-12) ** 2


def estimate_homography_ransac(src, dst, n_iter=500, tau=3.0, refit=True, normalize=True,
                               seed=0, adaptive=False, p=0.99, block=256):
    """Homography from putative matches with RANSAC; the DLT computes every model.

    src, dst   (N, 2) matched points, first and second image (x, y)
    n_iter     samples drawn (E4: 20 / 100 / 500); with adaptive=True, the most that may be drawn
    tau        inlier threshold on the transfer error, pixels (E4: 1 / 3 / 10)
    refit      E3: False -> return the best sample's 4-point model; True -> refit the DLT on all
               inliers of that model (Section 2.2 hint: the best sample is not the best homography)
    normalize  E3: Hartley normalization inside the DLT (both for samples and for the refit)
    seed       seed of the sample generator; run k of E4 uses seed + k
    adaptive   stop once N = log(1-p)/log(1-w^4) samples are drawn for the best inlier ratio w so far

    Returns (H, inliers, info). inliers is the boolean mask of the returned H at threshold tau.
    info: H_sample (4-point model), H_refit (None if refit is off), sample (4 indices),
          n_inliers, n_inliers_sample, inlier_ratio, iterations (samples actually drawn),
          iterations_needed (N for the final inlier ratio, p = 0.99), degenerate (samples skipped).
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    if n < 4:
        raise ValueError(f"RANSAC needs at least 4 matches, got {n}")
    rng = np.random.default_rng(seed)

    best = (-1, np.inf)                      # (inlier count, mean inlier error) of the best sample
    best_H, best_idx = None, None
    drawn = degenerate = 0
    need = n_iter
    while drawn < min(n_iter, need):
        k = min(block, n_iter - drawn)
        idx = np.argpartition(rng.random((k, n)), 4, axis=1)[:, :4]     # 4 distinct indices per sample
        bad = _degenerate(src[idx]) | _degenerate(dst[idx])
        Hs = dlt_homography(src[idx], dst[idx], normalize=normalize)
        err = transfer_error(Hs, src, dst)                              # (k, N)
        inl = err < tau
        cnt = inl.sum(axis=1)
        cnt[bad] = -1
        mean_err = np.where(cnt > 0, np.where(inl, err, 0).sum(axis=1) / np.maximum(cnt, 1), np.inf)
        for t in range(k):                    # sequential bookkeeping, so adaptive stopping is exact
            drawn += 1
            degenerate += int(bad[t])
            if (cnt[t], -mean_err[t]) > (best[0], -best[1]):
                best, best_H, best_idx = (int(cnt[t]), float(mean_err[t])), Hs[t], idx[t]
                if adaptive:
                    need = min(need, iterations_needed(best[0] / n, p))
            if adaptive and drawn >= need:
                break

    if best_H is None or best[0] < 4:
        raise RuntimeError("RANSAC found no model with 4 or more inliers")
    inl_sample = transfer_error(best_H, src, dst) < tau
    H_refit = None
    if refit:
        H_refit = dlt_homography(src[inl_sample], dst[inl_sample], normalize=normalize)
    H = H_refit if refit else best_H
    inliers = transfer_error(H, src, dst) < tau
    info = {
        "H_sample": best_H, "H_refit": H_refit, "sample": best_idx,
        "n_inliers": int(inliers.sum()), "n_inliers_sample": int(inl_sample.sum()),
        "inlier_ratio": float(inliers.mean()), "iterations": drawn,
        "iterations_needed": iterations_needed(inl_sample.mean(), p), "degenerate": degenerate,
    }
    return H, inliers, info
