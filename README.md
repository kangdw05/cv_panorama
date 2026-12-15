# Smartphone-video panorama — Computer Vision term project

A panorama pipeline written in NumPy (key-point detection, description, matching, homography
with RANSAC, chaining, warping, blending) and the comparison experiments E1a–E9.

## Setup

```
pip install -r requirements.txt
```

## Reproduce every number in the report

Run from the repository root (Python 3.13, NumPy, OpenCV, matplotlib as in `requirements.txt`).
Steps 1-2 are already done in the repository (frames and check points are committed); rerunning
them reproduces the same files.

```
# 1. frames (Set 1: overlap 0.8 -> 6 frames; Set 2: every 30 frames -> 8 frames)
python extract_frames.py data/set1-4.MOV --overlap 0.8 -o data/set1_frames
python extract_frames.py data/set2-2.MOV --set 2 --every 30 -o data/set2_frames
python main.py --check-data

# 2. check points, marked by hand (see below); E7's need data/e7/every60 (made by E7 or by
#    extract_frames.py data/set1-4.MOV --every 60 -o data/e7/every60)

# 3. E1b first: it selects the SIFT version that FINAL in pipeline/config.py holds for E2-E9
python main.py --exp E1b

# 4. every other experiment, then the final panoramas
python main.py --exp all
python main.py --panorama
```

Every run writes `config.json` (arguments, seed, library versions, command) next to its results.
RANSAC run k uses seed `--seed + k`, so the same command gives the same numbers.

## Repository contents

| Path | What |
|---|---|
| `data/set1-4.MOV`, `data/set2-2.MOV` | original videos used (iPhone 15 Pro, 1920x1080, 30 fps) |
| `data/set1_frames/`, `data/set2_frames/`, `data/e7/` | extracted frames with `summary.json` from `extract_frames.py` |
| `data/checkpoints_set1.json`, `data/checkpoints_e7.json` | hand-marked check points |
| `results/<EXP>/` | statistics (`metrics.csv`, `summary.json`, tables) and figures of each experiment |
| `results/panorama/` | final panoramas of Set 1 and Set 2 |
| `docs/dev_log.md` | dated log of what failed and what changed |
| `docs/ai_log.md` | record of AI use: questions, what was kept or changed, AI errors found |
| `docs/predictions.md` | predictions written before the experiments were run |
| `tools/mark_checkpoints.py` | check-point click tool |
| `tools/make_synthetic.py` | synthetic frames for testing the code only (never used for reported numbers) |
| `extract_frames.py`, `test_pairs.py` | provided with the assignment, unmodified |

## Data

```
python extract_frames.py data/set1-4.MOV --overlap 0.8 -o data/set1_frames
python extract_frames.py data/set2-2.MOV --set 2 --every 30 -o data/set2_frames
python main.py --check-data
```

Keep the project in a folder whose path has only ASCII characters: on Windows, OpenCV's
`imwrite` fails silently on other paths, and `extract_frames.py` then saves no frames.

### Check points (marked by hand)

```
python tools/mark_checkpoints.py --frames data/set1_frames --out data/checkpoints_set1.json
```

An image viewer that shows two adjacent frames side by side and records the pixel coordinates you
click: click a spot in the left frame, then the same spot in the right frame, five times per pair
(scroll to zoom, `u` undo, `n` next pair, `q` save and quit). It does not snap clicks to corners,
run a detector or matcher, or predict where a point should land, so the points do not depend on
the algorithm being evaluated (Section 2.3). Each finished pair is saved immediately; rerunning
continues with the unfinished pairs. Integer coordinates are pixel centres, (0, 0) is the
top-left pixel. `--src-keys` keys the pairs by original video frame (`"src30-src60"`) for E7.


E7 needs its own check points, on the frames that every interval keeps (multiples of 60 in the
original video). Run E7 once to extract the folders, then mark the every-60 frames with
original-frame keys, and run E7 again:

```
python main.py --exp E7
python tools/mark_checkpoints.py --frames data/e7/every60 --out data/checkpoints_e7.json --src-keys
python main.py --exp E7
```

The reported "error at the last frame" needs only the pairs from the reference (the middle common
frame) to the last one, so only those were marked (src180-src240 ... src360-src420, `--pairs 3-4
4-5 5-6 6-7`); `drift_first_px` is therefore empty.

## Pipeline: one function per step

| Step | Function | File |
|---|---|---|
| Detection | `detect(gray, method="harris" \| "sift")` → `detect_harris`, `detect_sift` | `pipeline/detect.py` |
| Description | `describe_sift` | `pipeline/describe.py` |
| Matching | `match_features` | `pipeline/match.py` |
| Homography | `estimate_homography_ransac` | `pipeline/homography.py` |
| Chaining | `chain_homographies` (+ `compute_canvas`) | `pipeline/chain.py` |
| Warping | `warp_image` | `pipeline/warp.py` |
| Blending | `blend_images` | `pipeline/blend.py` |

Shared building blocks, not steps: `filters.py` (Gaussian blur, gradients, local maxima),
`keypoints.py` (key-point format), `config.py` (SIFT settings and E1b flags), `io_utils.py`
(frames, check points, result files), `evaluate.py` (check-point reprojection error).

Only image/video I/O, colour conversion, drawing and `numpy.linalg` come from libraries. OpenCV
functions that replace a step are called only under `--cross-check`, to compare with our result.

## Experiments

Each experiment runs with one flag and writes `results/<EXP>/` (`config.json`, `metrics.csv`,
`summary.json`, `figs/`):

```
python main.py --exp E3
python main.py --exp all
```

| Flag | What varies | Scored by |
|---|---|---|
| `E1a` | Harris (fixed scale) vs. SIFT detector, same descriptor | correct matches / precision on 1.5x, 2x, 3x copies (`test_pairs.py`, tol 2 px) and on adjacent frames (check-point homography, tol 3 px) |
| `E1b` | SIFT improvements added one at a time from the lecture version, then each removed from the final version | correct matches / precision on 1.5x, 2x, 3x and 15°, 30°, 90° copies |
| `E2` | ratio test off / 0.6 / 0.75 / 0.9 | matches, inlier ratio, RANSAC iterations needed (theory and adaptive) |
| `E3` | 4-point model vs. refit, normalization on / off | reprojection error on the check points |
| `E4` | RANSAC iterations 20 / 100 / 500 x tau 1 / 3 / 10 px, 10 runs | inliers (also recounted at a common tau) and their variance |
| `E5` | forward vs. inverse warping x nearest vs. bilinear | holes (footprint pixels with no value) per frame and in the panorama |
| `E6` | blending band 0 / 10 / 50 / 200 px / whole overlap | seam jump (seam visibility) and gain-compensated ghosting per seam |
| `E7` | frames every 5 / 15 / 30 / 60 (extracted from `--video1` by `extract_frames.py --every N`) | inliers per pair; error at the last frame on hand-marked points (E7 check points) |
| `E8` | reference frame first vs. middle | area stretch per frame, canvas size (full and rendered) |
| `E9` | Set 2 (walking sideways, near object) through the same pipeline | stage where it breaks, inlier ratio vs. Set 1, second plane, residuals, ghosting |

Pipeline defaults shared by every experiment (each varies only its own setting): `--sift final`,
`--ratio 0.75`, `--tau 3`, `--iters 1000`, `--runs 10`, `--reference middle`, `--seed 0`.
E1a/E1b options: `--test-frame` (default: the middle frame), `--tol`, `--tol-adjacent`,
`--e1b-order scale_range,desc_interp,...` (order in which E1b adds the improvements).

E1b keeps an improvement when, summed over the six copies, correct matches rise by at least 1%
without precision falling by more than 1 point (or precision rises by at least 1 point without
correct matches falling by more than 1%). The version it selects is what `FINAL` in
`pipeline/config.py` should hold for E2-E9; the run prints a note when they differ.
Repeated point pairs (one point described at two orientations) are removed before any count.

## Final panoramas

```
python main.py --panorama                 # Set 1 and Set 2 -> results/panorama/
python main.py --panorama --sets 1 --band whole
```

The whole pipeline once per set with the defaults above: SIFT (`--sift final`), ratio test,
RANSAC + refit on the inliers with normalized DLT, chaining to the `--reference` frame, inverse
warping with bilinear interpolation, and linear alpha blending over `--band` (px, or `whole` for
the whole overlap as in class). The default, 50 px, was chosen from E6 on Set 1: seam jump 0.13
and ghosting 0.24 gray levels, against 3.08 / 0 for a hard seam and 0.01 / 4.18 for the whole
overlap.

Outputs: `set1_panorama.jpg`, `set2_panorama.jpg` (full resolution; black = no frame),
`figs/set{1,2}_outlines.png` (frame outlines and indices), `pairs.csv` (matches and inliers per
pair), `summary.json` (reference frame, canvas, area stretch, seams, `H_to_ref`, time per step).
Set 2 is expected to fail: if a step raises, `summary.json` records which one and the run goes on;
a ghosted panorama is still saved. Whether a panorama is usable is judged by E9, not here.
