"""
Panorama pipeline. One function per step (Section 3):

    step           function                      module
    detection      detect(gray, method)          pipeline/detect.py   (detect_harris, detect_sift)
    description    describe_sift                 pipeline/describe.py
    matching       match_features                pipeline/match.py
    homography     estimate_homography_ransac    pipeline/homography.py
    chaining       chain_homographies            pipeline/chain.py        (+ compute_canvas)
    warping        warp_image                    pipeline/warp.py
    blending       blend_images                  pipeline/blend.py

Shared building blocks: filters.py (Gaussian blur, gradients, local maxima), keypoints.py
(the key-point format), config.py (SIFT settings and E1b flags), io_utils.py (files, results),
evaluate.py (check-point reprojection error).
"""
from .config import SiftConfig, LECTURE, E1B_IMPROVEMENTS
from .keypoints import Keypoints
from .detect import detect, detect_harris, detect_sift
from .describe import describe_sift
from .match import match_features, unique_matches
from .homography import estimate_homography_ransac, dlt_homography, apply_homography
from .chain import chain_homographies, compute_canvas, Canvas
from .warp import warp_image, Warped
from .blend import blend_images
from .evaluate import reprojection_error, homography_from_checkpoints

__all__ = ["SiftConfig", "LECTURE", "E1B_IMPROVEMENTS", "Keypoints",
           "detect", "detect_harris", "detect_sift", "describe_sift", "match_features", "unique_matches",
           "estimate_homography_ransac", "dlt_homography", "apply_homography",
           "chain_homographies", "compute_canvas", "Canvas", "warp_image", "Warped", "blend_images",
           "reprojection_error", "homography_from_checkpoints"]
