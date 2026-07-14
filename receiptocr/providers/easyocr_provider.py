"""EasyOCR provider adapter.

Requires the ``[easyocr]`` extra::

    pip install receiptocr[easyocr]
"""

from __future__ import annotations

from typing import Any

from PIL import Image

from receiptocr.models.receipt import OCRTextBlock
from receiptocr.providers.base import OCRProvider


@OCRProvider.register("easyocr")
class EasyOCRProvider(OCRProvider):
    """OCR backend powered by EasyOCR."""

    def __init__(self, **kwargs: Any) -> None:
        self._options = kwargs
        self._reader: Any = None  # lazy-loaded

    # ------------------------------------------------------------------

    @property
    def name(self) -> str:  # noqa: D401
        return "easyocr"

    @property
    def version(self) -> str | None:
        try:
            import easyocr  # noqa: F401

            return getattr(easyocr, "__version__", None)
        except ImportError:
            return None

    def recognize(self, image: Image.Image) -> list[OCRTextBlock]:
        if self._reader is None:
            try:
                import easyocr
            except ImportError as exc:
                raise ImportError(
                    "EasyOCR is required.  Install with: pip install receiptocr[easyocr]"
                ) from exc

            self._reader = easyocr.Reader(**self._options)

        # easyocr expects a numpy array or path; PIL Image works directly.
        raw = self._reader.readtext(image)

        blocks: list[OCRTextBlock] = []
        for item in raw:
            # item shape: (bbox, text, confidence)
            # bbox is list of 4 (x,y) tuples
            if len(item) < 3:
                continue
            ocr_bbox, text, confidence = item[0], item[1], item[2]

            bbox: list[float] = []
            for point in ocr_bbox:
                bbox.extend([float(point[0]), float(point[1])])

            blocks.append(
                OCRTextBlock(
                    text=str(text),
                    confidence=float(confidence),
                    bbox=bbox,
                )
            )
        return blocks
