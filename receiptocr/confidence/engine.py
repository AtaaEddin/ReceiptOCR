"""Confidence scoring engine.

Adjusts per-field confidence scores based on validation outcomes
and null-field detection.  This is the final quality gate before
the result is returned to the caller.
"""

from __future__ import annotations

import copy
from typing import Any

from receiptocr.models.output import ValidationResult
from receiptocr.models.receipt import FieldConfidence, ReceiptData


class ConfidenceEngine:
    """Adjust confidence scores using validation results.

    Rules
    -----
    - Null fields → confidence ``0.0``.
    - Fields that pass validation → confidence unchanged (× 1.0).
    - Fields that contribute to a failed validation → confidence × 0.5.
    """

    def compute(
        self,
        receipt: ReceiptData,
        validation: ValidationResult,
    ) -> ReceiptData:
        """Return a **new** :class:`ReceiptData` with adjusted confidence.

        The original *receipt* is never mutated.
        """
        # Deep copy so we don't mutate the original
        result = receipt.model_copy(deep=True)

        # --- Null fields → 0.0 -------------------------------------------
        nullable_fields: list[str] = [
            "merchant", "address", "date", "time", "currency",
            "subtotal", "tax", "tax_rate", "total", "payment_method",
            "tips", "discount", "receipt_number",
        ]

        for field_name in nullable_fields:
            fc: FieldConfidence | None = getattr(result, field_name, None)
            if fc is not None and fc.value is None:
                fc.confidence = 0.0
                fc.source = "null"

        # --- Validation-based adjustments --------------------------------
        if not validation.passed:
            # Identify which monetary fields contributed to failure
            failed_rules = {
                k for k, v in validation.rules.items() if v is False
            }

            monetary_fields: list[str] = [
                "subtotal", "tax", "tax_rate", "total", "tips", "discount",
            ]

            if "subtotal_tax_sum" in failed_rules:
                for fn in ["subtotal", "tax", "total"]:
                    self._halve_confidence(result, fn)

            if "total_exists" in failed_rules:
                self._halve_confidence(result, "total")

            if "prices_non_negative" in failed_rules:
                for fn in monetary_fields:
                    self._halve_if_negative(result, fn)

            if "currency_valid" in failed_rules:
                self._halve_confidence(result, "currency")

            if "date_valid" in failed_rules:
                self._halve_confidence(result, "date")

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _halve_confidence(receipt: ReceiptData, field_name: str) -> None:
        fc: FieldConfidence | None = getattr(receipt, field_name, None)
        if fc is not None and fc.confidence > 0:
            fc.confidence = round(fc.confidence * 0.5, 4)

    @staticmethod
    def _halve_if_negative(receipt: ReceiptData, field_name: str) -> None:
        fc: FieldConfidence | None = getattr(receipt, field_name, None)
        if fc is not None and fc.value is not None and float(fc.value) < 0:
            fc.confidence = round(fc.confidence * 0.5, 4)
