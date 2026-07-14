"""PaddleOCR provider adapter.

Requires the ``[paddle]`` extra::

    pip install receiptocr[paddle]
"""

from __future__ import annotations

from typing import Any

from PIL import Image

from receiptocr.models.receipt import OCRTextBlock
from receiptocr.providers.base import OCRProvider


@OCRProvider.register("paddle")
class PaddleOCRProvider(OCRProvider):
    """OCR backend powered by PaddlePaddle's PaddleOCR."""

    def __init__(self, **kwargs: Any) -> None:
        self._options = kwargs
        self._engine: Any = None  # lazy-loaded

    # ------------------------------------------------------------------

    @property
    def name(self) -> str:  # noqa: D401
        return "paddle"

    @property
    def version(self) -> str | None:
        try:
            import paddleocr  # noqa: F401

            return getattr(paddleocr, "__version__", None)
        except ImportError:
            return None

    def recognize(self, image: Image.Image) -> list[OCRTextBlock]:
        if self._engine is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:
                raise ImportError(
                    "PaddleOCR is required.  Install with: pip install receiptocr[paddle]"
                ) from exc

            self._engine = PaddleOCR(**self._options)

        # PaddleOCR expects a numpy array or file path; PIL image works directly.
        raw = self._engine.ocr(image, cls=True)

        blocks: list[OCRTextBlock] = []
        if not raw:
            return blocks

        for line_group in raw:
            if not line_group:
                continue
            for item in line_group:
                # item shape: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]], (text, confidence)
                if not item or len(item) < 2:
                    continue
                box_points, (text, confidence) = item[0], item[1]
                bbox: list[float] = []
                for point in box_points:
                    bbox.extend([float(point[0]), float(point[1])])
                blocks.append(
                    OCRTextBlock(
                        text=str(text),
                        confidence=float(confidence),
                        bbox=bbox,
                    )
                )
        return blocks
