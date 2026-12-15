#!/usr/bin/env python3
"""
main.py — command-line entry point. Every experiment runs with a single flag:

    python main.py --exp E3            # one experiment -> results/E3/
    python main.py --exp all           # every experiment
    python main.py --check-data        # check the frame folders and the check-point file
    python main.py --panorama          # final panoramas of Set 1 and Set 2 -> results/panorama/

Frames come from extract_frames.py, e.g.
    python extract_frames.py data/set1-4.MOV --overlap 0.8 -o data/set1_frames
    python extract_frames.py data/set2-2.MOV --set 2 --every 30 -o data/set2_frames
"""
import argparse
import os
import sys

from experiments import EXPERIMENTS, run_experiment
from pipeline.io_utils import load_frame_set, load_checkpoints


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Panorama pipeline and comparison experiments (E1a-E9).")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--exp", choices=list(EXPERIMENTS) + ["all"], help="experiment to run")
    mode.add_argument("--check-data", action="store_true", help="check frame folders and check points, then exit")
    mode.add_argument("--panorama", action="store_true",
                      help="build the final panoramas with the pipeline defaults -> <out>/panorama/")

    p.add_argument("--set1", default="data/set1_frames", help="Set 1 frame folder (extract_frames.py output)")
    p.add_argument("--set2", default="data/set2_frames", help="Set 2 frame folder (walking sideways)")
    p.add_argument("--video1", default="data/set1-4.MOV", help="Set 1 video, used by E7 to extract every-N frames")
    p.add_argument("--checkpoints", default="data/checkpoints_set1.json", help="hand-marked check points (JSON)")
    p.add_argument("--out", default="results", help="results folder; each experiment writes <out>/<EXP>/")
    p.add_argument("--cache", default="cache", help="feature cache folder")
    p.add_argument("--seed", type=int, default=0, help="base random seed (RANSAC run k uses seed + k)")
    p.add_argument("--canvas-cap-mp", type=float, default=25.0,
                   help="largest canvas rendered, in megapixels; sizes beyond it are still reported")
    p.add_argument("--cross-check", action="store_true",
                   help="also run OpenCV's version of a step and report the difference (debugging only)")

    # pipeline defaults shared by every experiment; each experiment varies only its own setting
    d = p.add_argument_group("pipeline defaults")
    d.add_argument("--sift", choices=["final", "lecture"], default="final",
                   help="SIFT version used by E2-E9 (pipeline/config.py FINAL or LECTURE)")
    d.add_argument("--ratio", type=float, default=0.75, help="ratio test threshold (E2 varies it)")
    d.add_argument("--tau", type=float, default=3.0, help="RANSAC inlier threshold in px (E4 varies it)")
    d.add_argument("--iters", type=int, default=1000, help="RANSAC samples (E4 varies it)")
    d.add_argument("--runs", type=int, default=10, help="RANSAC runs with seeds seed..seed+runs-1")
    d.add_argument("--tau-eval", type=float, default=3.0,
                   help="common threshold used to recount inliers when comparing different tau (E4)")
    d.add_argument("--reference", default="middle", help="reference frame: first | middle | index (E8 varies it)")

    d.add_argument("--band", type=_band, default=50.0,
                   help='blending band in px, or "whole" for the whole overlap, used by --panorama (default 50: chosen from E6)')

    f = p.add_argument_group("--panorama")
    f.add_argument("--sets", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2],
                   help="which sets to stitch, e.g. 1 or 1,2 (default 1,2)")

    e = p.add_argument_group("E1a / E1b")
    e.add_argument("--test-frame", type=int, default=None,
                   help="Set 1 frame the downscaled / rotated copies are made from (default: middle frame)")
    e.add_argument("--tol", type=float, default=2.0, help="test_pairs.correct_matches tolerance on the copies (px)")
    e.add_argument("--tol-adjacent", type=float, default=3.0,
                   help="tolerance for adjacent frames, scored against the check-point homography (px)")
    e.add_argument("--e1b-order", default=None,
                   help="comma-separated order in which E1b adds the improvements "
                        "(default: pipeline/config.py E1B_IMPROVEMENTS order)")

    e7 = p.add_argument_group("E7")
    e7.add_argument("--e7-dir", default=None,
                    help="where E7 extracts the every-N frame folders (default: <set1 parent>/e7)")
    e7.add_argument("--checkpoints-e7", default=None,
                    help="check points keyed by original frame, e.g. {\"src0-src60\": ...}, marked on the "
                         "every-60 frames (default: <set1 parent>/checkpoints_e7.json)")
    return p.parse_args(argv)


def _band(s):
    if s == "whole":
        return s
    v = float(s)
    if v < 0:
        raise argparse.ArgumentTypeError("band must be >= 0 or 'whole'")
    return v


def check_data(args):
    ok = True
    for label, folder in (("Set 1", args.set1), ("Set 2", args.set2)):
        try:
            fs = load_frame_set(folder)
        except (FileNotFoundError, ValueError) as e:
            print(f"{label}: {e}")
            ok = False
            continue
        s = fs.summary
        w, h = fs.sizes[0]
        print(f"{label}: {folder}  {len(fs)} frames, {w}x{h}, selection '{s['selection']['mode']}', "
              f"source frames {fs.src_frames[0]}..{fs.src_frames[-1]}")
        for warn in s.get("warnings", []):
            print(f"  capture warning: {warn}")
        if label == "Set 1":
            if not os.path.isfile(args.checkpoints):
                print(f"  check points: {args.checkpoints} not found")
                ok = False
                continue
            try:
                cps = load_checkpoints(args.checkpoints, fs)
            except ValueError as e:
                print(f"  check points: {e}")
                ok = False
                continue
            adjacent = [(i, i + 1) for i in range(len(fs) - 1)]
            missing = [f"{i}-{j}" for i, j in adjacent if (i, j) not in cps]
            print(f"  check points: {len(cps)} pairs, {sum(len(v) for v in cps.values())} points"
                  + (f"; adjacent pairs without points: {', '.join(missing)}" if missing else ""))
    return ok


def main(argv=None):
    args = parse_args(argv)
    if args.ratio >= 1.0 or args.ratio <= 0.0:
        sys.exit("--ratio must be in (0, 1); E2 runs the test switched off by itself")
    if args.check_data:
        sys.exit(0 if check_data(args) else 1)
    if args.panorama:
        if any(s not in (1, 2) for s in args.sets):
            sys.exit("--sets takes 1, 2 or 1,2")
        from experiments.panorama import run as make_panoramas
        print("== panorama ==")
        make_panoramas(args)
        return
    names = list(EXPERIMENTS) if args.exp == "all" else [args.exp]
    for name in names:
        print(f"== {name} ==")
        run_experiment(name, args)


if __name__ == "__main__":
    main()
