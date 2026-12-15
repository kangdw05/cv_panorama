#!/usr/bin/env python3
"""
mark_checkpoints.py — an image viewer that records the pixel coordinates you click (Section 2.3,
"Check points": pick five points by hand ... read their pixel coordinates with any image viewer).

    python tools/mark_checkpoints.py --frames data/set1_frames --out data/checkpoints_set1.json

Two extracted frames are shown side by side (frame i left, frame j right). Click a physical spot
in the left frame, then the same spot in the right frame; repeat five times per pair. Points are
numbered so you can see which belong together.

What this tool deliberately does NOT do, so that the points never depend on the algorithm being
evaluated: it does not snap clicks to corners, does not run any detector or matcher, and does not
predict where a point should land in the second frame. The two frames zoom independently.

Controls
    left click     mark a point (left frame first, then right frame)
    scroll wheel   zoom in/out around the cursor (each frame separately)
    r              reset the zoom of both frames
    u / backspace  undo the last click
    n / enter      save this pair and go to the next one
    q              save and quit (closing the window also saves)

Coordinates follow the convention of the pipeline and test_pairs.py: integer values are pixel
centres, so the top-left pixel is (0, 0) and x runs to the right, y downwards.

The JSON is {"0-1": [[x, y, x', y'], ...], ...}; with --src-keys the keys name original video
frames ("src30-src60") so that one set of points serves several extraction runs (E7). Other keys
already in the file are kept. Every finished pair is written to disk immediately.
"""
import argparse
import json
import os
import sys


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.io_utils import load_frame_set   # noqa: E402

COLOR, TEXT2 = "#f47230", "#666666"
KEYS = "click: mark   scroll: zoom   r: reset zoom   u: undo   n: next pair   q: save & quit"


def pair_key(fs, i, j, src_keys):
    return f"src{fs.src_frames[i]}-src{fs.src_frames[j]}" if src_keys else f"{i}-{j}"


def parse_pairs(specs, n_frames):
    """['0-1', '2-3'] -> [(0, 1), (2, 3)]; default: every adjacent pair."""
    if not specs:
        return [(i, i + 1) for i in range(n_frames - 1)]
    out = []
    for s in specs:
        a, b = (int(v) for v in s.split("-"))
        if not (0 <= a < n_frames and 0 <= b < n_frames) or a == b:
            raise SystemExit(f"--pairs {s}: frames must be two different indices in 0..{n_frames - 1}")
        out.append((a, b))
    return out


def load_json(path):
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    """One pair per line, so the file stays readable and diffs stay small."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lines = []
    for k, pts in data.items():
        body = ", ".join("[" + ", ".join(f"{v:.2f}" for v in p) + "]" for p in pts)
        lines.append(f'  {json.dumps(k)}: [{body}]')
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("{\n" + ",\n".join(lines) + "\n}\n")
    os.replace(tmp, path)


class Marker:
    """State of one marking session. The matplotlib callbacks only translate events into the
    calls below, so the logic can be tested without a window."""

    def __init__(self, fs, pairs, out, src_keys=False, n_points=5, redo=False):
        self.fs, self.out, self.src_keys, self.n_points = fs, out, src_keys, n_points
        self.data = load_json(out)
        self.todo = [(i, j) for (i, j) in pairs
                     if redo or len(self.data.get(pair_key(fs, i, j, src_keys), [])) < n_points]
        self.skipped = len(pairs) - len(self.todo)
        self.k = 0
        self.left, self.right = [], []          # clicked points of the current pair
        self.message = ""
        self._load_pair()

    # -- pair handling ---------------------------------------------------------------------
    @property
    def done(self):
        return self.k >= len(self.todo)

    @property
    def pair(self):
        return self.todo[self.k]

    @property
    def key(self):
        i, j = self.pair
        return pair_key(self.fs, i, j, self.src_keys)

    def _load_pair(self):
        self.left, self.right = [], []
        if self.done:
            return
        for p in self.data.get(self.key, []):    # continue a pair that was left unfinished
            self.left.append((p[0], p[1]))
            self.right.append((p[2], p[3]))

    def expecting(self):
        return "left" if len(self.left) == len(self.right) else "right"

    # -- edits -----------------------------------------------------------------------------
    def click(self, side, x, y):
        """Record a click at (x, y) in pixel coordinates of the left or right frame."""
        if self.done:
            return False
        if side != self.expecting():
            self.message = f"click the {self.expecting()} frame now"
            return False
        i, j = self.pair
        w, h = self.fs.sizes[i if side == "left" else j]
        if not (-0.5 <= x <= w - 0.5 and -0.5 <= y <= h - 0.5):
            self.message = "outside the frame"
            return False
        (self.left if side == "left" else self.right).append((float(x), float(y)))
        self.message = ""
        return True

    def undo(self):
        if len(self.left) > len(self.right):
            self.left.pop()
        elif self.right:
            self.right.pop()

    def points(self):
        """Completed correspondences of the current pair as [[x, y, x', y'], ...]."""
        return [[*a, *b] for a, b in zip(self.left, self.right)]

    def save(self):
        if not self.done and self.points():
            self.data[self.key] = self.points()
        write_json(self.out, self.data)

    def next_pair(self):
        """Save and advance. Returns False (and stays) when the pair has too few points."""
        n = len(self.points())
        if n < self.n_points and self.message != "confirm":
            self.message = "confirm"
            return False
        self.save()
        self.k += 1
        self.message = ""
        self._load_pair()
        return True

    def status(self):
        if self.done:
            return "all pairs marked - press q or close the window"
        i, j = self.pair
        n = len(self.points())
        head = f"pair {self.key}  (frame {i} | frame {j})   [{self.k + 1}/{len(self.todo)}]   points {n}/{self.n_points}"
        if self.message == "confirm":
            return head + f"   only {n} points: press n again to accept"
        if self.message:
            return head + f"   ({self.message})"
        if n >= self.n_points and self.expecting() == "left":
            return head + "   press n for the next pair (or keep adding)"
        return head + f"   -> click point {len(self.right) + 1} in the {self.expecting().upper()} frame"


# ──────────────────────────────────────────────────────────────────────────────
# Window
# ──────────────────────────────────────────────────────────────────────────────

def run_gui(m):
    import matplotlib.pyplot as plt
    import cv2

    for name in ("keymap.home", "keymap.back", "keymap.quit", "keymap.forward", "keymap.save"):
        plt.rcParams[name] = [k for k in plt.rcParams[name] if k not in ("r", "u", "n", "q", "backspace", "enter")]

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.07, wspace=0.05)
    fig.text(0.5, 0.02, KEYS, ha="center", color=TEXT2, fontsize=9)
    side_of = {axl: "left", axr: "right"}
    shown = {}

    def draw_pair():
        for ax in (axl, axr):
            ax.clear()
        if m.done:
            fig.suptitle(m.status(), fontsize=11)
            fig.canvas.draw_idle()
            return
        i, j = m.pair
        for ax, f in ((axl, i), (axr, j)):
            img = cv2.cvtColor(m.fs.load(f), cv2.COLOR_BGR2RGB)
            ax.imshow(img, interpolation="nearest")       # integer coordinates = pixel centres
            ax.set_title(f"frame {f}  ({m.fs.files[f]}, src {m.fs.src_frames[f]})", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            shown[ax] = (img.shape[1], img.shape[0])
        draw_points()

    def draw_points():
        for ax in (axl, axr):
            for artist in list(ax.lines) + list(ax.texts):
                artist.remove()
        for ax, pts in ((axl, m.left), (axr, m.right)):
            for n, (x, y) in enumerate(pts, 1):
                ax.plot([x], [y], marker="+", markersize=14, markeredgewidth=1.6, color=COLOR)
                ax.plot([x], [y], marker="o", markersize=14, markerfacecolor="none",
                        markeredgewidth=1.0, color="white")
                ax.annotate(str(n), (x, y), xytext=(8, 8), textcoords="offset points", fontsize=10,
                            fontweight="bold", color="white",
                            bbox=dict(boxstyle="round,pad=0.15", fc="#191919", ec="none", alpha=0.75))
        fig.suptitle(m.status(), fontsize=11)
        fig.canvas.draw_idle()

    def on_click(ev):
        toolbar = getattr(fig.canvas, "toolbar", None)
        if toolbar is not None and str(getattr(toolbar, "mode", "")):
            return                                        # the zoom / pan tool is active
        if ev.button != 1 or ev.inaxes not in side_of or ev.xdata is None:
            return
        m.click(side_of[ev.inaxes], ev.xdata, ev.ydata)
        draw_points()

    def on_scroll(ev):
        ax = ev.inaxes
        if ax not in shown or ev.xdata is None:
            return
        f = 1 / 1.5 if ev.button == "up" else 1.5
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        w, h = shown[ax]
        nw = min((x1 - x0) * f, w)
        nh = min((y0 - y1) * f, h)                        # y axis is inverted for images
        cx = ev.xdata - (ev.xdata - x0) * nw / (x1 - x0)
        cy = ev.ydata - (ev.ydata - y1) * nh / (y0 - y1)
        cx = min(max(cx, -0.5), w - 0.5 - nw)
        cy = min(max(cy, -0.5), h - 0.5 - nh)
        ax.set_xlim(cx, cx + nw)
        ax.set_ylim(cy + nh, cy)
        fig.canvas.draw_idle()

    def on_key(ev):
        if ev.key == "r":
            for ax, (w, h) in shown.items():
                ax.set_xlim(-0.5, w - 0.5)
                ax.set_ylim(h - 0.5, -0.5)
            fig.canvas.draw_idle()
        elif ev.key in ("u", "backspace"):
            m.undo()
            m.message = ""
            draw_points()
        elif ev.key in ("n", "enter"):
            k = m.k
            m.next_pair()
            if m.k != k:
                draw_pair()
            else:
                draw_points()
        elif ev.key == "q":
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", lambda ev: m.save())
    draw_pair()
    plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", required=True, help="folder written by extract_frames.py")
    p.add_argument("--out", required=True, help="check-point JSON to create or extend")
    p.add_argument("--pairs", nargs="*", help="pairs to mark, e.g. 0-1 3-4 (default: every adjacent pair)")
    p.add_argument("--src-keys", action="store_true", help="key pairs by original video frame (for E7)")
    p.add_argument("--points", type=int, default=5, help="points per pair (default 5)")
    p.add_argument("--redo", action="store_true", help="also show pairs that already have enough points")
    a = p.parse_args(argv)

    fs = load_frame_set(a.frames)
    m = Marker(fs, parse_pairs(a.pairs, len(fs)), a.out, a.src_keys, a.points, a.redo)
    if m.skipped:
        print(f"{m.skipped} pair(s) already have {a.points} points in {a.out} (use --redo to change them)")
    if m.done:
        print("nothing to mark")
        return
    print(f"marking {len(m.todo)} pair(s) -> {a.out}")
    run_gui(m)
    done = {k: len(v) for k, v in m.data.items()}
    print("saved:", ", ".join(f"{k} ({n} pts)" for k, n in done.items()) or "nothing")


if __name__ == "__main__":
    main()
