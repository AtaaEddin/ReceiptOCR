"""General-purpose helpers used across the pipeline.

These are pure functions with no pipeline dependencies so they
can be imported and tested in isolation.
"""

from __future__ import annotations

import math
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import IO, Any

from PIL import Image


def normalize_image_path(
    path: str | Path | bytes | IO[bytes] | Image.Image,
) -> Image.Image:
    """Accept many input types and return a PIL Image in RGB mode.

    Parameters
    ----------
    path:
        File-system path, raw bytes, a file-like object, or an
        already-loaded ``PIL.Image.Image``.

    Returns
    -------
    PIL.Image.Image
        The image converted to RGB.

    Raises
    ------
    FileNotFoundError
        If a string/Path is given but does not exist.
    ValueError
        If the input type is not supported.
    """
    if isinstance(path, Image.Image):
        img = path
    elif isinstance(path, (bytes, bytearray)):
        img = Image.open(BytesIO(path))
    elif isinstance(path, Path):
        img = Image.open(path)
    elif isinstance(path, str):
        img = Image.open(Path(path))
    elif hasattr(path, "read"):
        img = Image.open(path)  # type: ignore[arg-type]
    else:
        raise ValueError(f"Unsupported input type: {type(path)!r}")

    # Convert to RGB so downstream stages get consistent mode
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def load_pdf_pages(pdf_path: str | Path) -> list[Image.Image]:
    """Render every page of a PDF to a PIL Image.

    Requires the ``[pdf]`` extra (``pymupdf``).
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError(
            "PyMuPDF is required for PDF support. "
            "Install with: pip install receiptocr[pdf]"
        ) from exc

    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc = fitz.open(str(path))
    pages: list[Image.Image] = []
    for page in doc:
        pix = page.get_pixmap()
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        pages.append(img)
    doc.close()
    return pages


def compute_bbox_from_points(points: list[tuple[float, float]]) -> list[float]:
    """Convert a list of (x, y) points to a flat ``[x1, y1, x2, y2, ...]`` bbox.

    The result is ordered as ``[x1, y1, x2, y2, x3, y3, x4, y4]`` (quad).
    """
    bbox: list[float] = []
    for x, y in points:
        bbox.extend([float(x), float(y)])
    return bbox


def merge_dicts_deep(d1: dict[str, Any], d2: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *d2* into *d1* (a new dict is returned).

    Values in *d2* take precedence. Nested dicts are merged rather
    than overwritten.
    """
    result = dict(d1)
    for key, value in d2.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_dicts_deep(result[key], value)
        else:
            result[key] = value
    return result


def generate_processing_id() -> str:
    """Return a fresh UUID4 string suitable as a processing run identifier."""
    return str(uuid.uuid4())


def parse_date_fuzzy(date_str: str) -> datetime | None:
    """Try to parse *date_str* into a ``datetime`` using dateutil.

    Returns ``None`` if parsing fails rather than raising.
    """
    try:
        from dateutil import parser as _dateutil_parser

        return _dateutil_parser.parse(date_str)
    except (ImportError, ValueError, OverflowError):
        return None


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp *value* to the range ``[min_val, max_val]``."""
    return max(min_val, min(value, max_val))


def round_currency(value: float, decimals: int = 2) -> float:
    """Round *value* to *decimals* places using banker's rounding (ROUND_HALF_EVEN).

    This avoids the bias of always rounding 0.5 up.
    """
    return float(round(value, decimals))
