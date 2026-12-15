"""
Experiment registry: `python main.py --exp E3` imports experiments/e3.py and calls run(args).

Each experiment module defines run(args) and writes its outputs through
pipeline.io_utils.ResultWriter to <args.out>/<EXP>/.
"""
import importlib

EXPERIMENTS = {
    "E1a": "experiments.e1a",   # Harris vs SIFT detector
    "E1b": "experiments.e1b",   # SIFT improvements, added one at a time and removed one at a time
    "E2": "experiments.e2",     # ratio test off / 0.6 / 0.75 / 0.9
    "E3": "experiments.e3",     # 4-point vs refit, with / without normalization
    "E4": "experiments.e4",     # RANSAC iterations x tau, variance over 10 runs
    "E5": "experiments.e5",     # forward / inverse x nearest / bilinear warping
    "E6": "experiments.e6",     # blending band widths
    "E7": "experiments.e7",     # frame interval
    "E8": "experiments.e8",     # reference frame first vs middle
    "E9": "experiments.e9",     # parallax (Set 2)
}


def run_experiment(name, args):
    try:
        module = importlib.import_module(EXPERIMENTS[name])
    except ModuleNotFoundError as e:
        if e.name == EXPERIMENTS[name]:
            print(f"{name}: not implemented yet ({EXPERIMENTS[name].replace('.', '/')}.py)")
            return False
        raise
    module.run(args)
    return True
