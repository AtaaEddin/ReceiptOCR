"""Image preprocessing engine.

Transforms raw receipt images into optimal OCR input through a chain
of deterministic, guarded steps.  Each step returns a **new** image
(immutable principle) or the same image unchanged on failure.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from receiptocr.config import PreprocessConfig


class PreprocessEngine:
    """Apply a configurable chain of preprocessing steps to an image.

    Parameters
    ----------
    config:
        Controls which steps are enabled and their parameters.
    """

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config = config or PreprocessConfig()

    # ------------------------------------------------------------------
    # Public entry-point
    # ------------------------------------------------------------------

    def process(self, image: Image.Image) -> Image.Image:
        """Run all enabled steps in order and return the result.

        Each step is independently guarded — a failure in one step is
        logged and the image passes through unchanged.
        """
        img = image

        if self.config.auto_rotate:
            img = self._auto_rotate(img)

        if self.config.deskew:
            img = self._deskew(img)

        if self.config.denoise:
            img = self._denoise(img)

        if self.config.enhance_contrast:
            img = self._enhance_contrast(img)

        if self.config.crop_edges:
            img = self._crop_edges(img)

        if self.config.perspective_correct:
            img = self._perspective_correct(img)

        img = self._upscale(img, self.config.upscale_min_width)

        return img

    # ------------------------------------------------------------------
    # Individual steps
    # ------------------------------------------------------------------

    def _auto_rotate(self, image: Image.Image) -> Image.Image:
        """Correct orientation based on EXIF orientation tag.

        Maps the common EXIF orientation values:
        - 3 → 180°
        - 6 → 90° CW
        - 8 → 270° CW (= 90° CCW)
        """
        try:
            exif = image.getexif()
            orientation_key = 0x0112  # Orientation tag
            orientation = exif.get(orientation_key)

            if orientation is None:
                return image

            rotation_map: dict[int, int] = {
                3: 180,
                6: 270,  # 90° CW = 270° in PIL (which rotates CCW)
                8: 90,   # 270° CW = 90° in PIL
            }

            angle = rotation_map.get(orientation)
            if angle is not None:
                return image.rotate(angle, expand=True, resample=Image.Resampling.LANCZOS)

            return image
        except Exception as exc:
            print(f"[preprocess] auto_rotate skipped: {exc}")
            return image

    def _deskew(self, image: Image.Image) -> Image.Image:
        """Correct slight rotation by detecting the dominant angle.

        Uses a projection-profile approach on the edge map to find
        the angle that produces the sharpest horizontal gradient, then
        rotates the image to compensate.
        """
        try:
            gray = np.array(image.convert("L"))

            # Simple edge detection via Sobel-like gradient
            gy = np.abs(np.diff(gray.astype(np.float64), axis=0))
            # Threshold to binary edges
            threshold = np.mean(gy) + np.std(gy)
            edges = (gy > threshold).astype(np.float64)

            best_angle = 0.0
            best_score = -1.0

            # Search over small angles
            for angle_10x in range(-150, 151, 5):  # -15.0° to +15.0° in 0.5° steps
                angle = angle_10x / 10.0
                rotated = _rotate_array(edges, angle)
                # Score = sum of squared row-variance (sharper lines → higher variance)
                row_sums = rotated.sum(axis=1)
                score = float(np.var(row_sums))
                if score > best_score:
                    best_score = score
                    best_angle = angle

            if abs(best_angle) < 0.5:
                return image  # negligible skew

            return image.rotate(best_angle, expand=True, resample=Image.Resampling.LANCZOS)
        except Exception as exc:
            print(f"[preprocess] deskew skipped: {exc}")
            return image

    def _denoise(self, image: Image.Image) -> Image.Image:
        """Remove salt-and-pepper noise and smooth camera artifacts.

        Applies a median filter followed by a light Gaussian blur,
        both via PIL (no OpenCV dependency).
        """
        try:
            img = image.filter(ImageFilter.MedianFilter(size=3))
            img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
            return img
        except Exception as exc:
            print(f"[preprocess] denoise skipped: {exc}")
            return image

    def _enhance_contrast(self, image: Image.Image) -> Image.Image:
        """Boost contrast to improve OCR on faded receipts."""
        try:
            enhancer = ImageEnhance.Contrast(image)
            return enhancer.enhance(1.3)
        except Exception as exc:
            print(f"[preprocess] enhance_contrast skipped: {exc}")
            return image

    def _crop_edges(self, image: Image.Image) -> Image.Image:
        """Automatically crop to the receipt boundary.

        Converts to grayscale, thresholds to find the receipt region,
        and crops to the bounding box of the foreground content.
        """
        try:
            gray = np.array(image.convert("L"))

            # Adaptive threshold: use Otsu-like approach
            threshold = np.mean(gray) * 0.8
            mask = gray < threshold

            if not mask.any():
                return image

            rows = np.any(mask, axis=1)
            cols = np.any(mask, axis=0)
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]

            # Add small padding (2% of dimensions)
            pad_r = max(1, int((rmax - rmin) * 0.02))
            pad_c = max(1, int((cmax - cmin) * 0.02))
            rmin = max(0, rmin - pad_r)
            rmax = min(gray.shape[0] - 1, rmax + pad_r)
            cmin = max(0, cmin - pad_c)
            cmax = min(gray.shape[1] - 1, cmax + pad_c)

            # Only crop if we're removing at least 5% of area on any side
            h, w = gray.shape
            cropped_h = rmax - rmin + 1
            cropped_w = cmax - cmin + 1
            if cropped_h < 0.9 * h or cropped_w < 0.9 * w:
                return image.crop((int(cmin), int(rmin), int(cmax + 1), int(rmax + 1)))

            return image
        except Exception as exc:
            print(f"[preprocess] crop_edges skipped: {exc}")
            return image

    def _perspective_correct(self, image: Image.Image) -> Image.Image:
        """Flatten a skewed receipt by detecting its four corners.

        Finds the largest quadrilateral contour and applies a perspective
        warp to produce a rectangular output.  Skipped if fewer than 4
        corners are detected.
        """
        try:
            gray = np.array(image.convert("L"))

            # Threshold
            threshold = np.mean(gray) * 0.8
            binary = (gray < threshold).astype(np.uint8) * 255

            # Find extreme points of the foreground
            coords = np.column_stack(np.where(binary > 0))
            if len(coords) < 4:
                return image

            # Convex hull → approximate to 4 corners
            hull = _convex_hull(coords)
            if len(hull) < 4:
                return image

            corners = _approximate_polygon(hull, 4)
            if corners is None or len(corners) < 4:
                return image

            # Order corners: top-left, top-right, bottom-right, bottom-left
            corners = _order_quad(corners)

            src = np.array(corners, dtype=np.float32)
            h, w = binary.shape

            # Compute output dimensions
            width_top = math.dist(src[0], src[1])
            width_bottom = math.dist(src[3], src[2])
            max_width = int(max(width_top, width_bottom))

            height_left = math.dist(src[0], src[3])
            height_right = math.dist(src[1], src[2])
            max_height = int(max(height_left, height_right))

            if max_width < 10 or max_height < 10:
                return image

            dst = np.array(
                [
                    [0, 0],
                    [max_width - 1, 0],
                    [max_width - 1, max_height - 1],
                    [0, max_height - 1],
                ],
                dtype=np.float32,
            )

            matrix = _perspective_matrix(src, dst)
            if matrix is None:
                return image

            result = image.transform(
                (max_width, max_height),
                Image.Transform.PERSPECTIVE,
                data=matrix,
                resample=Image.Resampling.BICUBIC,
            )
            return result
        except Exception as exc:
            print(f"[preprocess] perspective_correct skipped: {exc}")
            return image

    def _upscale(self, image: Image.Image, min_width: int) -> Image.Image:
        """Upscale the image if its width is below *min_width*."""
        try:
            w, h = image.size
            if w >= min_width:
                return image

            scale = min_width / w
            new_w = int(w * scale)
            new_h = int(h * scale)
            return image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        except Exception as exc:
            print(f"[preprocess] upscale skipped: {exc}")
            return image


# ======================================================================
# Module-level helpers (pure numpy)
# ======================================================================


def _rotate_array(arr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a 2-D numpy array by *angle_deg* degrees (bilinear)."""
    from PIL import Image as _Image

    pil = _Image.fromarray((arr * 255).astype(np.uint8))
    rotated = pil.rotate(angle_deg, expand=False, fillcolor=0, resample=_Image.Resampling.BILINEAR)
    return np.array(rotated).astype(np.float64) / 255.0


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Compute the convex hull of 2-D points using the gift-wrapping algorithm."""
    if len(points) < 3:
        return points

    # Sort by x, then y
    pts = points[points[:, 1].argsort()]
    pts = pts[pts[:, 0].argsort(kind="stable")]

    def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper: list[np.ndarray] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return np.array(lower[:-1] + upper[:-1])


def _approximate_polygon(
    hull: np.ndarray, n_corners: int
) -> np.ndarray | None:
    """Reduce a convex hull to *n_corners* using the Douglas-Peucker algorithm."""
    if len(hull) <= n_corners:
        return hull

    # Use PIL's built-in approximation via convex hull
    pil_points = [(int(p[1]), int(p[0])) for p in hull]  # PIL uses (x, y) = (col, row)

    from PIL import Image as _Img

    # Create a tiny mask and use getbbox-style approach
    # Simple iterative reduction: keep the n_corners points that maximize area
    best_area = 0.0
    best_combo: list[int] = []

    from itertools import combinations

    n = len(hull)
    for combo in combinations(range(n), n_corners):
        area = _polygon_area(hull[list(combo)])
        if area > best_area:
            best_area = area
            best_combo = list(combo)

    if not best_combo:
        return None
    return hull[best_combo]


def _polygon_area(pts: np.ndarray) -> float:
    """Shoelace formula for polygon area."""
    n = len(pts)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += pts[i][1] * pts[j][0]
        area -= pts[j][1] * pts[i][0]
    return abs(area) / 2.0


def _order_quad(corners: np.ndarray) -> list[tuple[float, float]]:
    """Order four corners as: top-left, top-right, bottom-right, bottom-left."""
    pts = [(float(c[1]), float(c[0])) for c in corners]  # (x, y) format

    # Sum and difference to find corners
    s = [p[0] + p[1] for p in pts]
    d = [p[0] - p[1] for p in pts]

    tl = pts[s.index(min(s))]
    br = pts[s.index(max(s))]
    tr = pts[d.index(max(d))]
    bl = pts[d.index(min(d))]

    return [tl, tr, br, bl]


def _perspective_matrix(
    src: np.ndarray, dst: np.ndarray
) -> list[float] | None:
    """Compute an 8-element perspective transform matrix (PIL format).

    Returns the 8 coefficients ``[a, b, c, d, e, f, g, h]``
    for ``Image.Transform.PERSPECTIVE``.  The implicit last row
    of the 3×3 matrix is ``[0, 0, 1]``.
    """
    try:
        # Solve the 8-equation system for perspective transform
        # Using numpy's least-squares solver
        n = 4
        a = np.zeros((2 * n, 8), dtype=np.float64)
        b = np.zeros(2 * n, dtype=np.float64)

        for i in range(n):
            sx, sy = src[i]
            dx, dy = dst[i]
            a[2 * i] = [sx, sy, 1, 0, 0, 0, -dx * sx, -dx * sy]
            a[2 * i + 1] = [0, 0, 0, sx, sy, 1, -dy * sx, -dy * sy]
            b[2 * i] = dx
            b[2 * i + 1] = dy

        result, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
        # PIL PERSPECTIVE expects [a, b, c, d, e, f, g, h]
        # where the transform matrix is [[a,b,c],[d,e,f],[g,h,1]]
        return [float(result[i]) for i in range(8)]
    except np.linalg.LinAlgError:
        return None
