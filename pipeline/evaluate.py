"""
Evaluation helpers that do not depend on the algorithm being evaluated.

reprojection_error          Section 2.3: mean distance between H applied to each hand-marked point
                            of the first frame and the point marked in the second
homography_from_checkpoints a homography fitted to the hand-marked points only (5 points, DLT),
                            used as the reference transform for adjacent frames in E1a
"""
import numpy as np

from .homography import apply_homography, dlt_homography


def reprojection_error(H, pts):
    """Mean reprojection error of H on check points pts (K, 4) = [[x, y, x', y'], ...], in pixels
    of the second frame. Also returns the per-point errors: (mean, errors)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 4)
    proj = apply_homography(H, pts[:, :2])
    e = np.linalg.norm(proj - pts[:, 2:], axis=1)
    return float(np.mean(e)), e


def homography_from_checkpoints(pts):
    """DLT (normalized) on the check points alone: a reference H that no matcher has touched."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 4)
    if len(pts) < 4:
        raise ValueError("at least 4 check points are needed to fit a homography")
    return dlt_homography(pts[:, :2], pts[:, 2:], normalize=True)
