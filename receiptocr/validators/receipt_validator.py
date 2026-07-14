"""Built-in rule-based receipt validator.

Applies a comprehensive set of validation rules covering arithmetic
consistency, data quality, and schema completeness.  Every rule is
recorded in the :class:`ValidationResult` for downstream inspection.
"""

from __future__ import annotations

import re
from datetime import datetime

from receiptocr.models.output import ValidationResult
from receiptocr.models.receipt import ReceiptData
from receiptocr.validators.base import Validator

# Tolerance for monetary approximate-equality checks.
_DEFAULT_TOLERANCE = 0.02


class ReceiptValidator(Validator):
    """Rule-based validation covering standard receipt checks.

    Rules
    -----
    1. ``total_exists`` — total must be present.
    2. ``subtotal_tax_sum`` — subtotal + tax ≈ total (within tolerance).
    3. ``items_sum`` — sum(item totals) ≈ subtotal.
    4. ``prices_non_negative`` — all monetary values ≥ 0.
    5. ``quantities_positive`` — all item quantities > 0 (when present).
    6. ``date_valid`` — date is parseable (when present).
    7. ``currency_valid`` — currency is a 3-letter ISO 4217 code.
    8. ``consistency_warnings`` — general quality warnings.

    Parameters
    ----------
    tolerance:
        Relative tolerance for monetary approximate-equality checks.
    """

    name = "default"

    def __init__(self, tolerance: float = _DEFAULT_TOLERANCE) -> None:
        self.tolerance = tolerance

    def validate(self, receipt: ReceiptData) -> ValidationResult:
        rules: dict[str, bool | str] = {}
        warnings: list[str] = []

        # --- Rule 1: total exists -------------------------------------------
        if receipt.total is not None and receipt.total.value is not None:
            rules["total_exists"] = True
        else:
            rules["total_exists"] = False
            warnings.append("Missing total")

        # --- Rule 2: subtotal + tax ≈ total ---------------------------------
        if self._all_present(receipt.subtotal, receipt.tax, receipt.total):
            expected = float(receipt.subtotal.value) + float(receipt.tax.value)
            actual = float(receipt.total.value)
            if actual == 0:
                rules["subtotal_tax_sum"] = True
            else:
                diff = abs(expected - actual) / max(abs(actual), 1e-9)
                rules["subtotal_tax_sum"] = diff <= self.tolerance
                if not rules["subtotal_tax_sum"]:
                    warnings.append(
                        f"subtotal({receipt.subtotal.value}) + tax({receipt.tax.value}) "
                        f"!= total({receipt.total.value}) within {self.tolerance:.0%}"
                    )
        else:
            rules["subtotal_tax_sum"] = "skipped — missing fields"

        # --- Rule 3: sum(items) ≈ subtotal ----------------------------------
        if receipt.subtotal is not None and receipt.subtotal.value is not None and receipt.items:
            item_sum = sum(
                (item.total_price or item.unit_price or 0) for item in receipt.items
            )
            expected = float(receipt.subtotal.value)
            if expected == 0:
                rules["items_sum"] = True
            else:
                diff = abs(item_sum - expected) / max(abs(expected), 1e-9)
                rules["items_sum"] = diff <= self.tolerance
                if not rules["items_sum"]:
                    warnings.append(
                        f"sum(items)={item_sum:.2f} != subtotal({receipt.subtotal.value})"
                    )
        else:
            rules["items_sum"] = "skipped — missing subtotal or items"

        # --- Rule 4: prices non-negative ------------------------------------
        all_prices = [
            receipt.subtotal, receipt.tax, receipt.total,
            receipt.tips, receipt.discount,
        ]
        non_negative = True
        for fc in all_prices:
            if fc is not None and fc.value is not None and float(fc.value) < 0:
                non_negative = False
                warnings.append("Negative monetary value detected")
                break
        rules["prices_non_negative"] = non_negative

        # --- Rule 5: quantities positive ------------------------------------
        all_positive = True
        for item in receipt.items:
            if item.quantity is not None and item.quantity <= 0:
                all_positive = False
                warnings.append(f"Non-positive quantity detected: {item.quantity}")
                break
        rules["quantities_positive"] = all_positive

        # --- Rule 6: date valid ---------------------------------------------
        if receipt.date is not None and receipt.date.value is not None:
            rules["date_valid"] = self._is_valid_date(str(receipt.date.value))
            if not rules["date_valid"]:
                warnings.append(f"Invalid date: {receipt.date.value}")
        else:
            rules["date_valid"] = "skipped — missing"

        # --- Rule 7: currency valid -----------------------------------------
        if receipt.currency is not None and receipt.currency.value is not None:
            is_valid = bool(re.match(r"^[A-Z]{3}$", str(receipt.currency.value)))
            rules["currency_valid"] = is_valid
            if not is_valid:
                warnings.append(
                    f"Currency '{receipt.currency.value}' is not a 3-letter ISO code"
                )
        else:
            rules["currency_valid"] = "skipped — missing"

        # --- Rule 8: consistency warnings -----------------------------------
        if (
            receipt.total is not None
            and receipt.total.value is not None
            and float(receipt.total.value) == 0
        ):
            warnings.append("Total is zero — receipt may be a return or void")

        if receipt.items and not receipt.subtotal:
            warnings.append("Items present but subtotal is missing")

        rules["consistency_warnings"] = len(warnings) == 0

        # Only boolean rules count toward passed; string values are "skipped"
        passed = all(v for v in rules.values() if isinstance(v, bool))
        return ValidationResult(passed=passed, rules=rules, warnings=warnings)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _all_present(*fields: object) -> bool:
        """Return True if every field is non-None and has a non-None value."""
        for f in fields:
            if f is None:
                return False
            if hasattr(f, "value") and f.value is None:  # type: ignore[union-attr]
                return False
        return True

    @staticmethod
    def _is_valid_date(date_str: str) -> bool:
        """Check if *date_str* is parseable by common formats."""
        formats = [
            "%Y-%m-%d",
            "%d/%m/%Y",
            "%m/%d/%Y",
            "%Y-%m-%d %H:%M:%S",
            "%d.%m.%Y",
            "%d-%m-%Y",
        ]
        for fmt in formats:
            try:
                datetime.strptime(date_str, fmt)
                return True
            except ValueError:
                continue

        # Fallback: try dateutil if available
        try:
            from dateutil import parser as _dp

            _dp.parse(date_str)
            return True
        except (ImportError, ValueError, OverflowError):
            return False
