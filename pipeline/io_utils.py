"""
I/O helpers: frame folders written by extract_frames.py, hand-marked check points, and the
result writer that every experiment uses.

Only image I/O and colour conversion come from OpenCV here (allowed by Section 2.2).
"""
import csv
import json
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import cv2


# ──────────────────────────────────────────────────────────────────────────────
# Image files. cv2.imread / cv2.imwrite fail silently on Windows when the path has non-ASCII
# characters (e.g. a Korean user or folder name), so the bytes go through NumPy instead.
# ──────────────────────────────────────────────────────────────────────────────

def imread(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that also works with non-ASCII paths. Raises instead of returning None."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, flags) if data.size else None
    if img is None:
        raise IOError(f"could not read image {path}")
    return img


def imwrite(path, img, params=()):
    """cv2.imwrite that also works with non-ASCII paths. Raises instead of returning False."""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img, list(params))
    if not ok:
        raise IOError(f"could not encode image for {path}")
    buf.tofile(path)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# Frame folders (output of extract_frames.py)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FrameSet:
    """The frames of one extraction run, in saved order (frame_000, frame_001, ...).

    `src_frames[i]` is the index of saved frame i in the original video, taken from
    summary.json["saved"]. It links frames across runs with different --every / --overlap.
    """
    folder: str
    summary: dict
    files: list
    src_frames: list
    sizes: list          # (width, height) of each saved frame

    def __len__(self):
        return len(self.files)

    def path(self, i):
        return os.path.join(self.folder, self.files[i])

    def load(self, i, gray=False):
        """Saved frame i as BGR uint8, or as grayscale float32 in [0, 1] when gray=True."""
        img = imread(self.path(i), cv2.IMREAD_COLOR)
        return to_gray(img) if gray else img

    def index_of_src(self, src_frame):
        """Saved index of an original video frame, or None when this run did not keep it."""
        try:
            return self.src_frames.index(int(src_frame))
        except ValueError:
            return None

    @property
    def name(self):
        return os.path.basename(os.path.normpath(self.folder))


def load_frame_set(folder):
    """Read summary.json of an extract_frames.py output folder and check that every frame exists."""
    summary_path = os.path.join(folder, "summary.json")
    if not os.path.isfile(summary_path):
        raise FileNotFoundError(f"{summary_path} not found: run extract_frames.py with -o {folder} first")
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    saved = summary.get("saved", [])
    if not saved:
        raise ValueError(f"{summary_path} lists no saved frames")
    missing = [s["file"] for s in saved if not os.path.isfile(os.path.join(folder, s["file"]))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} frames listed in summary.json are missing, e.g. {missing[0]}")
    return FrameSet(folder=folder, summary=summary,
                    files=[s["file"] for s in saved],
                    src_frames=[int(s["src_frame"]) for s in saved],
                    sizes=[(int(s["width"]), int(s["height"])) for s in saved])


def to_gray(bgr):
    """BGR uint8 -> grayscale float32 in [0, 1]. Accepts an image that is already grayscale."""
    if bgr.ndim == 3:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = bgr.astype(np.float32)
    return g / 255.0 if bgr.dtype == np.uint8 else g


# ──────────────────────────────────────────────────────────────────────────────
# Hand-marked check points
# ──────────────────────────────────────────────────────────────────────────────

def _parse_pair_key(key, frames):
    """'0-1' -> saved indices (0, 1); 'src0-src60' -> saved indices of those original frames.

    Returns (i, j) or None when a 'src' key names a frame that this run did not keep.
    """
    a, b = key.split("-")
    if a.startswith("src") and b.startswith("src"):
        i, j = frames.index_of_src(a[3:]), frames.index_of_src(b[3:])
        return None if i is None or j is None else (i, j)
    return int(a), int(b)


def load_checkpoints(path, frames, min_points=5):
    """Load check points saved as {"0-1": [[x, y, x', y'], ...], ...} (Section 2.3).

    Keys may also name original video frames, {"src0-src60": [...]}, so that one set of points
    serves every extraction run that kept those frames (used by E7).

    Returns {(i, j): array (K, 4) float64} keyed by saved frame indices, where (x, y) is in
    frame i and (x', y') in frame j. Raises on malformed entries or points outside the frames.
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for key, pts in raw.items():
        ij = _parse_pair_key(key, frames)
        if ij is None:
            continue
        i, j = ij
        if not (0 <= i < len(frames) and 0 <= j < len(frames)):
            raise ValueError(f"check point key '{key}' names a frame outside 0..{len(frames) - 1}")
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"check points '{key}' must be a list of [x, y, x', y'], got shape {arr.shape}")
        for (k, (w, h)) in ((i, frames.sizes[i]), (j, frames.sizes[j])):
            xy = arr[:, :2] if k == i else arr[:, 2:]
            if np.any(xy < -0.5) or np.any(xy[:, 0] > w - 0.5) or np.any(xy[:, 1] > h - 0.5):
                raise ValueError(f"check points '{key}' fall outside frame {k} ({w}x{h})")
        if len(arr) < min_points:
            print(f"  warning: '{key}' has {len(arr)} check points (Section 2.3 asks for {min_points})")
        out[(i, j)] = arr
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Result writing
# ──────────────────────────────────────────────────────────────────────────────

class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        return super().default(o)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, cls=_NumpyEncoder)


def save_csv(path, rows):
    """Write a list of dicts as CSV; the header is the union of keys in first-seen order."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()})


class ResultWriter:
    """Writes one experiment's outputs to <root>/<exp>/ (a fixed path, replaced on every run).

        config.json   every argument, seed and library version, so each number can be reproduced
        metrics.csv   long format: one row per (pair, setting, run)
        summary.json  the aggregates that go into the report tables
        figs/*.png    figures
    """

    def __init__(self, root, exp, config):
        self.root = os.path.abspath(root)
        self.dir = os.path.join(self.root, exp)
        # replace the previous run of this experiment only, so old files never mix with new ones
        if os.path.isdir(self.dir):
            if os.path.commonpath([self.root, os.path.abspath(self.dir)]) != self.root:
                raise ValueError(f"refusing to clear {self.dir}: not inside {self.root}")
            shutil.rmtree(self.dir)
        os.makedirs(os.path.join(self.dir, "figs"))
        self.rows = []
        save_json(os.path.join(self.dir, "config.json"), {
            "experiment": exp,
            "run_at": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(sys.argv),
            "config": config,
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "opencv": cv2.__version__},
        })

    def add_row(self, **row):
        self.rows.append(row)

    def save_metrics(self, name="metrics.csv"):
        save_csv(os.path.join(self.dir, name), self.rows)

    def save_csv(self, name, rows):
        save_csv(os.path.join(self.dir, name), rows)

    def save_json(self, name, obj):
        save_json(os.path.join(self.dir, name), obj)

    def save_figure(self, fig, name, dpi=150):
        import matplotlib.pyplot as plt
        p = os.path.join(self.dir, "figs", name if name.endswith(".png") else name + ".png")
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return p

    def save_image(self, name, img):
        """Save a BGR uint8 (or float in [0, 1]) image, e.g. a panorama."""
        if img.dtype != np.uint8:
            img = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        p = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return imwrite(p, img)
