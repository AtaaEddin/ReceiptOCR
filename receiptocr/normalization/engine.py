"""OCR output normalization engine.

Converts provider-specific OCR output into a uniform
:class:`~receiptocr.models.receipt.OCRTextBlock` list and ensures
every block satisfies the canonical schema (text, confidence 0–1,
optional bbox).
"""

from __future__ import annotations

from receiptocr.models.receipt import OCRTextBlock


class NormalizationEngine:
    """Normalise raw OCR blocks into a consistent, sorted format.

    Steps:
    1. Filter out blocks with empty or whitespace-only text.
    2. Clamp confidence to [0, 1].
    3. Ensure bbox, when present, is ``list[float]``.
    4. Sort by vertical position (y₁) then horizontal (x₁) for
       top-to-bottom, left-to-right reading order.
    """

    def normalize(
        self,
        ocr_blocks: list[OCRTextBlock],
        provider_name: str = "",
    ) -> list[OCRTextBlock]:
        """Return normalised blocks sorted in reading order.

        Parameters
        ----------
        ocr_blocks:
            Raw blocks from an OCR provider.
        provider_name:
            Identifier of the provider that produced *ocr_blocks*
            (stored for provenance; not used for logic).
        """
        result: list[OCRTextBlock] = []

        for block in ocr_blocks:
            text = block.text.strip()
            if not text:
                continue

            conf = max(0.0, min(1.0, block.confidence))

            bbox = block.bbox
            if bbox is not None:
                bbox = [float(v) for v in bbox]

            result.append(
                OCRTextBlock(text=text, confidence=conf, bbox=bbox)
            )

        # Sort: primary key = top of bbox (y₁), secondary = left (x₁)
        def _sort_key(b: OCRTextBlock) -> tuple[float, float]:
            if b.bbox and len(b.bbox) >= 4:
                # bbox is [x1, y1, x2, y2, ...]  → y₁ is index 1, x₁ is index 0
                return (b.bbox[1], b.bbox[0])
            return (0.0, 0.0)

        result.sort(key=_sort_key)
        return result
