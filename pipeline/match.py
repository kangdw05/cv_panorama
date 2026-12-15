"""
Step 3 — matching: match_features (nearest neighbour + Lowe's ratio test).
"""
import numpy as np


def match_features(desc_a, desc_b, ratio=0.75, return_info=False, chunk=2048):
    """Nearest-neighbour matching with Lowe's ratio test (Lowe 2004, Sec. 7.1).

    desc_a, desc_b  (N, D) and (M, D) descriptors
    ratio           keep a match when d1 < ratio * d2, where d1 and d2 are the Euclidean distances
                    to the nearest and second-nearest descriptor in desc_b. None = test off: every
                    descriptor in desc_a keeps its nearest neighbour. E2 uses None / 0.6 / 0.75 / 0.9.
    return_info     also return {"d1": ..., "d2": ..., "ratio": d1 / d2} for the kept matches
    chunk           rows of desc_a per block, so the N x M distance matrix is never built whole

    Returns (K, 2) int array of index pairs [i into desc_a, j into desc_b] — the format
    test_pairs.correct_matches expects — and the info dict when return_info=True.
    """
    a = np.asarray(desc_a, dtype=np.float64)
    b = np.asarray(desc_b, dtype=np.float64)
    if ratio is not None and not (0.0 < ratio <= 1.0):
        raise ValueError("ratio must be in (0, 1], or None to switch the test off")
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        empty = np.zeros((0, 2), np.int64)
        return (empty, {"d1": np.zeros(0), "d2": np.zeros(0), "ratio": np.zeros(0)}) if return_info else empty

    bb = np.sum(b * b, axis=1)
    nn1 = np.empty(n, np.int64)
    d1 = np.empty(n)
    d2 = np.full(n, np.inf)                       # no second neighbour when desc_b has one row
    for s in range(0, n, chunk):
        blk = a[s:s + chunk]
        # squared distances |a|^2 + |b|^2 - 2 a.b, clipped at 0 against rounding
        sq = np.maximum(np.sum(blk * blk, axis=1)[:, None] + bb[None, :] - 2.0 * blk @ b.T, 0.0)
        rows = np.arange(len(blk))
        if m >= 2:
            two = np.argpartition(sq, 1, axis=1)[:, :2]          # the two smallest, unordered
            first = np.where(sq[rows, two[:, 0]] <= sq[rows, two[:, 1]], two[:, 0], two[:, 1])
            second = np.where(first == two[:, 0], two[:, 1], two[:, 0])
            d2[s:s + len(blk)] = np.sqrt(sq[rows, second])
        else:
            first = np.zeros(len(blk), np.int64)
        nn1[s:s + len(blk)] = first
        d1[s:s + len(blk)] = np.sqrt(sq[rows, first])

    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(d2 > 0, d1 / d2, 1.0)        # d1 = d2 = 0 (identical duplicates): ambiguous
    keep = np.ones(n, bool) if ratio is None else (r < ratio)
    pairs = np.stack([np.nonzero(keep)[0], nn1[keep]], axis=1).astype(np.int64)
    if return_info:
        return pairs, {"d1": d1[keep], "d2": d2[keep], "ratio": r[keep]}
    return pairs


def unique_matches(xy_a, xy_b, pairs, decimals=3, return_index=False):
    """Drop matches whose point pair (x_a, y_a, x_b, y_b) repeats an earlier one.

    With multi_orient a location carries one descriptor per orientation, so the same physical
    correspondence can be matched several times. Counted as separate matches, such repeats would
    inflate the number of matches and of RANSAC inliers (E2, E4); they also let RANSAC draw the
    same point twice in a sample. Returns the kept rows of `pairs`, in their original order
    (and their row indices when return_index=True).
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if len(pairs) == 0:
        return (pairs, np.zeros(0, np.int64)) if return_index else pairs
    key = np.round(np.c_[np.asarray(xy_a)[pairs[:, 0]], np.asarray(xy_b)[pairs[:, 1]]], decimals)
    _, first = np.unique(key, axis=0, return_index=True)
    idx = np.sort(first)
    return (pairs[idx], idx) if return_index else pairs[idx]
