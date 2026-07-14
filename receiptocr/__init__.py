"""ReceiptOCR — Turn any receipt image into validated, structured JSON.

Usage::

    # Instance-based
    from receiptocr import ReceiptOCR, ReceiptConfig

    config = ReceiptConfig(provider="paddle")
    ocr = ReceiptOCR(config)
    result = ocr.extract("receipt.jpg")

    # Module-level convenience
    from receiptocr import extract
    result = extract("receipt.jpg")
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, ClassVar

from PIL import Image

from receiptocr.config import PreprocessConfig, ReceiptConfig, ValidationConfig
from receiptocr.models.output import ReceiptOutput
from receiptocr.models.receipt import (
    FieldConfidence,
    LineItem,
    OCRTextBlock,
    ReceiptData,
    ReceiptStructure,
)
from receiptocr.providers.base import OCRProvider
from receiptocr.llm.base import LLMProvider
from receiptocr.validators.base import Validator
from receiptocr.preprocess.engine import PreprocessEngine
from receiptocr.pipeline.engine import ReceiptPipeline

__version__ = "1.0.0"


class ReceiptOCR:
    """Main entry-point for the receipt extraction pipeline.

    Parameters
    ----------
    config:
        Pipeline configuration.  Uses sensible defaults when omitted.

    Examples
    --------
    ::

        ocr = ReceiptOCR()
        result = ocr.extract("receipt.jpg")

        # With custom config
        config = ReceiptConfig(provider="tesseract")
        ocr = ReceiptOCR(config)
        result = ocr.extract("receipt.jpg")
    """

    def __init__(self, config: ReceiptConfig | None = None) -> None:
        self._pipeline = ReceiptPipeline(config)

    def extract(
        self,
        source: str | Path | bytes | IO[bytes] | Image.Image,
        provider: str | None = None,
    ) -> ReceiptOutput:
        """Run the full pipeline on *source* and return structured output.

        Parameters
        ----------
        source:
            File path, bytes, file-like object, or PIL Image.
        provider:
            OCR provider name override.  Falls back to the config value.
        """
        return self._pipeline.process(source, provider)


def extract(
    source: str | Path | bytes | IO[bytes] | Image.Image,
    *,
    config: ReceiptConfig | None = None,
    provider: str | None = None,
) -> ReceiptOutput:
    """Module-level convenience for one-shot extraction.

    ::

        from receiptocr import extract
        result = extract("receipt.jpg")
    """
    return ReceiptOCR(config).extract(source, provider)
