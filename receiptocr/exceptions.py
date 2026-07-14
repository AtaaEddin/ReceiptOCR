"""Custom exceptions for the ReceiptOCR package.

Every exception inherits from ReceiptOCRError so callers can catch
the entire family with a single except clause, or pick a specific
sub-class for fine-grained control.
"""

from __future__ import annotations


class ReceiptOCRError(Exception):
    """Base exception for all ReceiptOCR errors."""

    def __init__(self, message: str = "", *, cause: Exception | None = None) -> None:
        super().__init__(message)
        self.cause = cause
        if cause is not None:
            self.__cause__ = cause


class PreprocessingError(ReceiptOCRError):
    """Raised when image preprocessing fails (rotation, deskew, crop, etc.)."""


class OCRProviderError(ReceiptOCRError):
    """Raised when an OCR provider encounters an error."""


class ExtractionError(ReceiptOCRError):
    """Raised when LLM / semantic extraction fails."""


class ValidationError(ReceiptOCRError):
    """Raised when receipt validation encounters a fatal error."""


class ConfigurationError(ReceiptOCRError):
    """Raised for invalid or missing configuration values."""


class PipelineInterruptedError(ReceiptOCRError):
    """Raised when the pipeline is stopped mid-execution."""
