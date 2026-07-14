"""Abstract base for receipt validators."""

from __future__ import annotations

from abc import ABC, abstractmethod

from receiptocr.models.output import ValidationResult
from receiptocr.models.receipt import ReceiptData


class Validator(ABC):
    """Abstract base for receipt validators.

    Concrete implementations define rules and return a
    :class:`~receiptocr.models.output.ValidationResult`.
    """

    name: str = "base"

    @abstractmethod
    def validate(self, receipt: ReceiptData) -> ValidationResult:
        """Validate *receipt* and return the result."""
        ...
