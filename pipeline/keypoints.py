"""
The key-point format shared by every detector and the descriptor.

Harris (fixed scale) and SIFT both return a `Keypoints`, so describe_sift() works on either one;
this is what lets E1a compare the two detectors "both with your descriptor".

Coordinates follow test_pairs.py: (x, y) = (column, row) in the INPUT image, with pixel centres
at integer coordinates. A SIFT key point found in octave o is converted back to input-image
coordinates by the detector, so x and y never depend on the octave.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Keypoints:
    x: np.ndarray          # (N,) float64, column in the input image
    y: np.ndarray          # (N,) float64, row in the input image
    sigma: np.ndarray      # (N,) float64, blur scale in input-image pixels (sets the descriptor window)
    octave: np.ndarray     # (N,) int, octave the point was found in (0 = input resolution)
    layer: np.ndarray      # (N,) float64, scale layer inside the octave (fractional after interpolation)
    response: np.ndarray   # (N,) float64, detector response (Harris R, or |DoG| for SIFT)
    angle: np.ndarray      # (N,) float64, orientation in radians; NaN until describe_sift assigns it

    @classmethod
    def from_arrays(cls, x, y, sigma, octave=0, layer=0.0, response=None, angle=None):
        x = np.asarray(x, dtype=np.float64).ravel()
        n = len(x)

        def col(v, dtype, default):
            v = default if v is None else v
            a = np.asarray(v, dtype=dtype)
            return np.full(n, a, dtype=dtype) if a.ndim == 0 else a.ravel().astype(dtype)

        return cls(x=x, y=col(y, np.float64, 0.0), sigma=col(sigma, np.float64, 0.0),
                   octave=col(octave, np.int64, 0), layer=col(layer, np.float64, 0.0),
                   response=col(response, np.float64, 0.0), angle=col(angle, np.float64, np.nan))

    @classmethod
    def empty(cls):
        return cls.from_arrays([], [], [])

    def __len__(self):
        return len(self.x)

    @property
    def xy(self):
        """(N, 2) array of (x, y), the format test_pairs.correct_matches expects."""
        return np.stack([self.x, self.y], axis=1)

    def subset(self, idx):
        """Key points selected by an index array or a boolean mask (fields stay aligned)."""
        return Keypoints(**{f: getattr(self, f)[idx] for f in self.__dataclass_fields__})

    @staticmethod
    def concat(parts):
        parts = [p for p in parts if len(p)]
        if not parts:
            return Keypoints.empty()
        return Keypoints(**{f: np.concatenate([getattr(p, f) for p in parts])
                            for f in Keypoints.__dataclass_fields__})
