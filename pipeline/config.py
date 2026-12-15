"""
SIFT settings, including the E1b improvement flags.

Every flag is off in the "lecture" preset, which is the SIFT described in Section 2.2. E1b turns
the flags on one at a time, then removes each from the final version (leave-one-out), so every
improvement must be independently switchable here.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SiftConfig:
    # ── scale space (lecture) ──
    n_octaves: int = 2            # Section 2.2: "at least two octaves"
    n_scales: int = 3             # s: DoG layers searched per octave (s + 3 Gaussian images)
    sigma0: float = 1.6           # blur of the first image of each octave (Lowe 2004, Sec. 3.3)
    sigma_in: float = 0.5         # blur assumed already present in the camera image
    contrast_thresh: float = 0.03  # keep |D| > this, image in [0, 1] (Lowe 2004, Sec. 4)
    border: int = 5               # ignore extrema this close to an octave image's edge
    edge_ratio: float = 10.0      # r in the principal-curvature test (used when edge_filter is on)

    # ── E1b improvements: detector ──
    upsample: bool = False        # double the input first: an extra finer octave (Lowe 2004, Sec. 3.3)
    more_octaves: bool = False    # as many octaves as the image size allows, instead of n_octaves
    subpixel: bool = False        # 3-D quadratic fit of position and scale (Lowe 2004, Sec. 4)
    edge_filter: bool = False     # reject edge responses by the Hessian ratio (Lowe 2004, Sec. 4.1)

    # ── E1b improvements: descriptor ──
    orient_interp: bool = False   # Gaussian-weighted orientation histogram, parabolic peak (Lowe 2004, Sec. 5)
    multi_orient: bool = False    # extra key point for every peak >= 80% of the highest (Lowe 2004, Sec. 5)
    desc_interp: bool = False     # window scaled by sigma, Gaussian weighting, trilinear binning (Lowe 2004, Sec. 6.1)
    norm: str = "l2"              # "l2" (lecture) | "clip": clip at 0.2 and renormalise (Lowe 2004, Sec. 6.1)
                                  # | "root": RootSIFT (Arandjelovic & Zisserman, CVPR 2012)

    def with_flags(self, **flags):
        return replace(self, **flags)

    def active(self):
        """The E1b improvements switched on in this configuration, by name."""
        return [name for name, change in E1B_IMPROVEMENTS if all(getattr(self, k) == v for k, v in change.items())]

    def describe(self):
        on = self.active()
        return "lecture" if not on else "+".join(on)


LECTURE = SiftConfig()

# The E1b improvements, each one switchable on its own. An entry can set several fields when they
# answer the same failure: "scale_range" adds the doubled octave and the extra octaves together,
# because both widen the scale range that the 3x downscaled pair needs. The two normalisations
# are alternatives for the same last step, so they share the field `norm`.
E1B_IMPROVEMENTS = [
    ("scale_range",   {"upsample": True, "more_octaves": True}),
    ("subpixel",      {"subpixel": True}),
    ("edge_filter",   {"edge_filter": True}),
    ("orient_interp", {"orient_interp": True}),
    ("multi_orient",  {"multi_orient": True}),
    ("desc_interp",   {"desc_interp": True}),
    ("norm_clip",     {"norm": "clip"}),
    ("norm_root",     {"norm": "root"}),
]


def improvement_off(name):
    """The field values that switch improvement `name` back to the lecture version."""
    change = dict(E1B_IMPROVEMENTS)[name]
    return {k: getattr(LECTURE, k) for k in change}


# The SIFT used by E2-E9 (the panorama pipeline): the version E1b selected on the real Set 1 data
# (2026-12-15, results/E1b/summary.json): scale_range + orient_interp + multi_orient +
# desc_interp + norm_root. subpixel, edge_filter and norm_clip did not pass the keep rule.
FINAL = LECTURE.with_flags(upsample=True, more_octaves=True, orient_interp=True, multi_orient=True,
                           desc_interp=True, norm="root")

PRESETS = {"lecture": LECTURE, "final": FINAL}
