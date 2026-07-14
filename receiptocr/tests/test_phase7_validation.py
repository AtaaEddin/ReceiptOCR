"""Tests for Phase 7 — Validation Engine."""

from __future__ import annotations

import pytest

from receiptocr.models.output import ValidationResult
from receiptocr.models.receipt import FieldConfidence, LineItem, ReceiptData
from receiptocr.validators.base import Validator
from receiptocr.validators.receipt_validator import ReceiptValidator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _fc(value: object, confidence: float = 0.9, source: str = "llm") -> FieldConfidence:
    return FieldConfidence(value=value, confidence=confidence, source=source)


def _valid_receipt() -> ReceiptData:
    return ReceiptData(
        merchant=_fc("Carrefour"),
        total=_fc(110.0),
        subtotal=_fc(100.0),
        tax=_fc(10.0),
        currency=_fc("USD"),
        date=_fc("2024-01-15"),
        items=[
            LineItem(name="Milk", quantity=2, unit_price=35.0, total_price=70.0),
            LineItem(name="Bread", quantity=1, unit_price=20.0, total_price=20.0),
            LineItem(name="Cheese", quantity=1, unit_price=10.0, total_price=10.0),
        ],
    )


# ---------------------------------------------------------------------------
# Validator ABC tests
# ---------------------------------------------------------------------------


class TestValidatorABC:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            Validator()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# ReceiptValidator tests
# ---------------------------------------------------------------------------


class TestReceiptValidator:
    def setup_method(self):
        self.validator = ReceiptValidator()

    def test_valid_receipt_passes(self):
        rd = _valid_receipt()
        result = self.validator.validate(rd)
        assert result.passed is True
        assert result.warnings == []

    def test_missing_total_fails(self):
        rd = ReceiptData()
        result = self.validator.validate(rd)
        assert result.passed is False
        assert result.rules["total_exists"] is False
        assert any("total" in w.lower() for w in result.warnings)

    def test_total_present_passes(self):
        rd = ReceiptData(total=_fc(50.0))
        result = self.validator.validate(rd)
        assert result.rules["total_exists"] is True

    def test_subtotal_tax_sum_correct(self):
        rd = ReceiptData(
            subtotal=_fc(100.0),
            tax=_fc(10.0),
            total=_fc(110.0),
        )
        result = self.validator.validate(rd)
        assert result.rules["subtotal_tax_sum"] is True

    def test_subtotal_tax_sum_mismatch(self):
        rd = ReceiptData(
            subtotal=_fc(100.0),
            tax=_fc(10.0),
            total=_fc(130.0),  # wrong
        )
        result = self.validator.validate(rd)
        assert result.rules["subtotal_tax_sum"] is False
        assert any("subtotal" in w for w in result.warnings)

    def test_subtotal_tax_sum_within_tolerance(self):
        rd = ReceiptData(
            subtotal=_fc(100.0),
            tax=_fc(10.0),
            total=_fc(111.5),  # 1.36% diff → within 2%
        )
        result = self.validator.validate(rd)
        assert result.rules["subtotal_tax_sum"] is True

    def test_subtotal_tax_sum_skipped_when_missing(self):
        rd = ReceiptData(total=_fc(50.0))
        result = self.validator.validate(rd)
        assert result.rules["subtotal_tax_sum"] == "skipped — missing fields"

    def test_items_sum_correct(self):
        rd = ReceiptData(
            subtotal=_fc(100.0),
            items=[
                LineItem(total_price=60.0),
                LineItem(total_price=40.0),
            ],
        )
        result = self.validator.validate(rd)
        assert result.rules["items_sum"] is True

    def test_items_sum_mismatch(self):
        rd = ReceiptData(
            subtotal=_fc(100.0),
            items=[
                LineItem(total_price=60.0),
                LineItem(total_price=30.0),  # sum = 90 ≠ 100
            ],
        )
        result = self.validator.validate(rd)
        assert result.rules["items_sum"] is False

    def test_items_sum_skipped_without_items(self):
        rd = ReceiptData(subtotal=_fc(100.0))
        result = self.validator.validate(rd)
        assert result.rules["items_sum"] == "skipped — missing subtotal or items"

    def test_prices_non_negative(self):
        rd = ReceiptData(
            total=_fc(50.0),
            subtotal=_fc(50.0),
            tax=_fc(0.0),
        )
        result = self.validator.validate(rd)
        assert result.rules["prices_non_negative"] is True

    def test_negative_price_fails(self):
        rd = ReceiptData(
            total=_fc(-10.0),
        )
        result = self.validator.validate(rd)
        assert result.rules["prices_non_negative"] is False
        assert any("negative" in w.lower() for w in result.warnings)

    def test_quantities_positive(self):
        rd = ReceiptData(
            total=_fc(50.0),
            items=[LineItem(quantity=2), LineItem(quantity=1)],
        )
        result = self.validator.validate(rd)
        assert result.rules["quantities_positive"] is True

    def test_zero_quantity_fails(self):
        rd = ReceiptData(
            total=_fc(50.0),
            items=[LineItem(quantity=0)],
        )
        result = self.validator.validate(rd)
        assert result.rules["quantities_positive"] is False

    def test_negative_quantity_fails(self):
        rd = ReceiptData(
            total=_fc(50.0),
            items=[LineItem(quantity=-1)],
        )
        result = self.validator.validate(rd)
        assert result.rules["quantities_positive"] is False

    def test_quantity_none_skipped(self):
        """Items with no quantity should not trigger the rule."""
        rd = ReceiptData(
            total=_fc(50.0),
            items=[LineItem(name="Milk")],  # no quantity
        )
        result = self.validator.validate(rd)
        assert result.rules["quantities_positive"] is True

    def test_valid_date(self):
        rd = ReceiptData(
            total=_fc(50.0),
            date=_fc("2024-01-15"),
        )
        result = self.validator.validate(rd)
        assert result.rules["date_valid"] is True

    def test_invalid_date(self):
        rd = ReceiptData(
            total=_fc(50.0),
            date=_fc("not-a-date"),
        )
        result = self.validator.validate(rd)
        assert result.rules["date_valid"] is False

    def test_date_missing_skipped(self):
        rd = ReceiptData(total=_fc(50.0))
        result = self.validator.validate(rd)
        assert result.rules["date_valid"] == "skipped — missing"

    def test_valid_currency(self):
        rd = ReceiptData(
            total=_fc(50.0),
            currency=_fc("USD"),
        )
        result = self.validator.validate(rd)
        assert result.rules["currency_valid"] is True

    def test_invalid_currency_too_short(self):
        rd = ReceiptData(
            total=_fc(50.0),
            currency=_fc("TL"),
        )
        result = self.validator.validate(rd)
        assert result.rules["currency_valid"] is False

    def test_invalid_currency_lowercase(self):
        rd = ReceiptData(
            total=_fc(50.0),
            currency=_fc("usd"),
        )
        result = self.validator.validate(rd)
        assert result.rules["currency_valid"] is False

    def test_currency_missing_skipped(self):
        rd = ReceiptData(total=_fc(50.0))
        result = self.validator.validate(rd)
        assert result.rules["currency_valid"] == "skipped — missing"

    def test_consistency_warnings_clean(self):
        rd = _valid_receipt()
        result = self.validator.validate(rd)
        assert result.rules["consistency_warnings"] is True

    def test_zero_total_warning(self):
        rd = ReceiptData(total=_fc(0.0))
        result = self.validator.validate(rd)
        assert any("zero" in w.lower() for w in result.warnings)

    def test_items_without_subtotal_warning(self):
        rd = ReceiptData(
            total=_fc(50.0),
            items=[LineItem(name="Milk")],
        )
        result = self.validator.validate(rd)
        assert any("subtotal is missing" in w.lower() for w in result.warnings)

    def test_custom_tolerance(self):
        validator = ReceiptValidator(tolerance=0.05)  # 5%
        rd = ReceiptData(
            subtotal=_fc(100.0),
            tax=_fc(10.0),
            total=_fc(114.0),  # 3.6% diff → within 5%
        )
        result = validator.validate(rd)
        assert result.rules["subtotal_tax_sum"] is True

    def test_all_rules_recorded(self):
        rd = _valid_receipt()
        result = self.validator.validate(rd)
        expected_rules = {
            "total_exists", "subtotal_tax_sum", "items_sum",
            "prices_non_negative", "quantities_positive",
            "date_valid", "currency_valid", "consistency_warnings",
        }
        assert set(result.rules.keys()) == expected_rules

    def test_result_is_validation_result_type(self):
        rd = ReceiptData(total=_fc(50.0))
        result = self.validator.validate(rd)
        assert isinstance(result, ValidationResult)
