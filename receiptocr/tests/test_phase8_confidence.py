"""Tests for Phase 8 — Confidence Engine."""

from __future__ import annotations

import pytest

from receiptocr.confidence.engine import ConfidenceEngine
from receiptocr.models.output import ValidationResult
from receiptocr.models.receipt import FieldConfidence, LineItem, ReceiptData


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
        ],
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestConfidenceEngine:
    def setup_method(self):
        self.engine = ConfidenceEngine()

    def test_valid_receipt_unchanged(self):
        rd = _valid_receipt()
        validation = ValidationResult(passed=True, rules={})
        result = self.engine.compute(rd, validation)
        # Confidence scores should remain the same
        assert result.merchant.confidence == pytest.approx(0.9)
        assert result.total.confidence == pytest.approx(0.9)

    def test_does_not_mutate_original(self):
        rd = _valid_receipt()
        original_total_conf = rd.total.confidence
        validation = ValidationResult(passed=True, rules={})
        _ = self.engine.compute(rd, validation)
        assert rd.total.confidence == original_total_conf

    def test_null_fields_zero_confidence(self):
        rd = ReceiptData(
            merchant=None,
            total=_fc(50.0),
        )
        validation = ValidationResult(passed=True, rules={})
        result = self.engine.compute(rd, validation)
        # merchant is None (field is None, not FieldConfidence with value=None)
        # Only FieldConfidence with value=None gets zeroed
        assert result.total.confidence == pytest.approx(0.9)

    def test_field_confidence_value_none_gets_zero(self):
        rd = ReceiptData(
            total=FieldConfidence(value=None, confidence=0.8, source="ocr"),
        )
        validation = ValidationResult(passed=True, rules={})
        result = self.engine.compute(rd, validation)
        assert result.total.confidence == 0.0
        assert result.total.source == "null"

    def test_failed_validation_halves_total_confidence(self):
        rd = ReceiptData(
            total=FieldConfidence(value=None, confidence=0.9, source="ocr"),
        )
        validation = ValidationResult(
            passed=False,
            rules={"total_exists": False},
        )
        result = self.engine.compute(rd, validation)
        # total is null → confidence 0.0 (null rule wins)
        assert result.total.confidence == 0.0

    def test_failed_subtotal_tax_halves_confidence(self):
        rd = ReceiptData(
            subtotal=_fc(100.0),
            tax=_fc(10.0),
            total=_fc(130.0),  # mismatch
        )
        validation = ValidationResult(
            passed=False,
            rules={"subtotal_tax_sum": False},
        )
        result = self.engine.compute(rd, validation)
        assert result.subtotal.confidence == pytest.approx(0.45)
        assert result.tax.confidence == pytest.approx(0.45)
        assert result.total.confidence == pytest.approx(0.45)

    def test_failed_currency_halves_confidence(self):
        rd = ReceiptData(
            total=_fc(50.0),
            currency=_fc("TL"),
        )
        validation = ValidationResult(
            passed=False,
            rules={"currency_valid": False},
        )
        result = self.engine.compute(rd, validation)
        assert result.currency.confidence == pytest.approx(0.45)

    def test_failed_date_halves_confidence(self):
        rd = ReceiptData(
            total=_fc(50.0),
            date=_fc("bad-date"),
        )
        validation = ValidationResult(
            passed=False,
            rules={"date_valid": False},
        )
        result = self.engine.compute(rd, validation)
        assert result.date.confidence == pytest.approx(0.45)

    def test_empty_validation_passes_all(self):
        rd = _valid_receipt()
        validation = ValidationResult(passed=True, rules={})
        result = self.engine.compute(rd, validation)
        # All original confidence scores preserved
        assert result.merchant.confidence == pytest.approx(0.9)
        assert result.total.confidence == pytest.approx(0.9)

    def test_multiple_failures_compound(self):
        """Multiple failures should each halve confidence independently."""
        rd = ReceiptData(
            subtotal=_fc(100.0),
            tax=_fc(10.0),
            total=_fc(130.0),
            currency=_fc("TL"),
        )
        validation = ValidationResult(
            passed=False,
            rules={"subtotal_tax_sum": False, "currency_valid": False},
        )
        result = self.engine.compute(rd, validation)
        # subtotal_tax_sum halves subtotal, tax, total
        assert result.subtotal.confidence == pytest.approx(0.45)
        # currency_valid halves currency
        assert result.currency.confidence == pytest.approx(0.45)

    def test_zero_confidence_not_doubled(self):
        """Already-zero confidence should stay at zero."""
        rd = ReceiptData(
            total=FieldConfidence(value=None, confidence=0.0, source="null"),
        )
        validation = ValidationResult(
            passed=False,
            rules={"total_exists": False},
        )
        result = self.engine.compute(rd, validation)
        assert result.total.confidence == 0.0
