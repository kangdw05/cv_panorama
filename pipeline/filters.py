"""
Low-level image filters in NumPy, shared by the detectors and the descriptor.

Section 2.2 allows libraries only for I/O, colour conversion, drawing and linear algebra, so
smoothing, gradients and local-maximum tests are written here instead of using cv2.GaussianBlur,
cv2.Sobel or scipy.ndimage.

Conventions: images are 2-D float arrays indexed [row, col] = [y, x]; borders are handled by
mirror padding without repeating the edge pixel (like OpenCV's BORDER_REFLECT_101).
"""
import numpy as np


def gaussian_kernel1d(sigma, truncate=3.0):
    """Normalised 1-D Gaussian of standard deviation `sigma`, radius ceil(truncate * sigma)."""
    if sigma <= 0:
        return np.ones(1)
    r = max(1, int(np.ceil(truncate * sigma)))
    t = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def convolve1d(img, kernel, axis):
    """Correlate `img` with a 1-D odd-length kernel along `axis` (0 = rows/y, 1 = columns/x).

    Implemented as a weighted sum of shifted copies: one vectorised pass per kernel tap.
    For the symmetric kernels used here, correlation and convolution are the same.
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    r = len(kernel) // 2
    if r == 0:
        return img * kernel[0]
    n = img.shape[axis]
    if r >= n:                                   # reflect padding needs r < n
        raise ValueError(f"kernel radius {r} too large for an image of size {n} along axis {axis}")
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="reflect")
    out = np.zeros(img.shape, dtype=np.float64)
    for i, w in enumerate(kernel):
        sl = [slice(None)] * img.ndim
        sl[axis] = slice(i, i + n)
        out += w * p[tuple(sl)]
    return out


def gaussian_blur(img, sigma, truncate=3.0):
    """Separable Gaussian smoothing (rows, then columns)."""
    if sigma <= 0:
        return np.asarray(img, dtype=np.float64).copy()
    k = gaussian_kernel1d(sigma, truncate)
    return convolve1d(convolve1d(np.asarray(img, dtype=np.float64), k, axis=0), k, axis=1)


def gradients(img):
    """Central differences: Ix = (I[y, x+1] - I[y, x-1]) / 2, Iy likewise along rows."""
    k = np.array([-0.5, 0.0, 0.5])
    return convolve1d(img, k, axis=1), convolve1d(img, k, axis=0)


def local_max_mask(resp, radius=1):
    """True where `resp` is >= every other value in its (2r+1) x (2r+1) neighbourhood.

    Pixels outside the image count as -inf, so maxima on the border are not suppressed here.
    """
    h, w = resp.shape
    p = np.pad(resp, radius, mode="constant", constant_values=-np.inf)
    mask = np.ones(resp.shape, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            mask &= resp >= p[radius + dy: radius + dy + h, radius + dx: radius + dx + w]
    return mask


def bilinear_sample(img, x, y):
    """Values of `img` at real-valued points (x, y) by bilinear interpolation.

    Returns (values, valid): points outside [0, w-1] x [0, h-1] get value 0 and valid False.
    x and y may have any (matching) shape.
    """
    h, w = img.shape
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    xc = np.clip(x, 0, w - 1)
    yc = np.clip(y, 0, h - 1)
    x0 = np.minimum(np.floor(xc).astype(np.int64), w - 2) if w > 1 else np.zeros_like(xc, np.int64)
    y0 = np.minimum(np.floor(yc).astype(np.int64), h - 2) if h > 1 else np.zeros_like(yc, np.int64)
    fx, fy = xc - x0, yc - y0
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    v = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
         + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)
    return np.where(valid, v, 0.0), valid
