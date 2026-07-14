"""Tesseract OCR provider adapter.

Requires the ``[tesseract]`` extra::

    pip install receiptocr[tesseract]
"""

from __future__ import annotations

from typing import Any

from PIL import Image

from receiptocr.models.receipt import OCRTextBlock
from receiptocr.providers.base import OCRProvider


@OCRProvider.register("tesseract")
class TesseractOCRProvider(OCRProvider):
    """OCR backend powered by Google's Tesseract via pytesseract."""

    def __init__(self, **kwargs: Any) -> None:
        self._options = kwargs

    # ------------------------------------------------------------------

    @property
    def name(self) -> str:  # noqa: D401
        return "tesseract"

    @property
    def version(self) -> str | None:
        try:
            import pytesseract  # noqa: F401

            return getattr(pytesseract, "__version__", None)
        except ImportError:
            return None

    def recognize(self, image: Image.Image) -> list[OCRTextBlock]:
        try:
            import pytesseract
        except ImportError as exc:
            raise ImportError(
                "pytesseract is required.  Install with: pip install receiptocr[tesseract]"
            ) from exc

        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

        blocks: list[OCRTextBlock] = []
        n_items = len(data.get("text", []))

        for i in range(n_items):
            text = str(data["text"][i]).strip()
            if not text:
                continue

            conf = float(data["conf"][i])
            # pytesseract returns -1 for unrecognised; map to 0
            if conf < 0:
                conf = 0.0
            else:
                conf = conf / 100.0  # normalise to 0-1

            x, y, w, h = (
                float(data["left"][i]),
                float(data["top"][i]),
                float(data["width"][i]),
                float(data["height"][i]),
            )
            bbox = [x, y, x + w, y, x + w, y + h, x, y + h]

            blocks.append(
                OCRTextBlock(text=text, confidence=conf, bbox=bbox)
            )

        return blocks
