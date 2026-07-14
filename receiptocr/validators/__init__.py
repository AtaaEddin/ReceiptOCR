"""Validation engine abstractions and built-in rules (Phase 7).

Re-exports the canonical ABC and the default receipt validator.
``DefaultValidator`` is kept as an alias for ``ReceiptValidator`` so
that existing ``from receiptocr.validators import DefaultValidator``
imports continue to work.
"""

from __future__ import annotations

from receiptocr.validators.base import Validator
from receiptocr.validators.receipt_validator import ReceiptValidator

# Backward-compatible alias.
DefaultValidator = ReceiptValidator

__all__ = [
    "Validator",
    "ReceiptValidator",
    "DefaultValidator",
]
