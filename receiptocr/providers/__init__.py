"""OCR and LLM provider abstractions.

Re-exports the canonical ABCs from their respective modules so that
existing ``from receiptocr.providers import OCRProvider`` imports
continue to work.

Concrete provider implementations are registered lazily when their
modules are imported.
"""

from __future__ import annotations

from receiptocr.providers.base import OCRProvider

# Eagerly import concrete providers so that they self-register with the
# OCRProvider registry.  Each file only imports its own SDK dependency.
try:
    from receiptocr.providers.paddle_provider import PaddleOCRProvider  # noqa: F401
except ImportError:
    pass

try:
    from receiptocr.providers.tesseract_provider import TesseractOCRProvider  # noqa: F401
except ImportError:
    pass

try:
    from receiptocr.providers.easyocr_provider import EasyOCRProvider  # noqa: F401
except ImportError:
    pass


def register_provider(name: str):  # type: ignore[no-untyped-def]
    """Convenience wrapper around :pymeth:`OCRProvider.register`."""
    return OCRProvider.register(name)


__all__ = [
    "OCRProvider",
    "register_provider",
]
