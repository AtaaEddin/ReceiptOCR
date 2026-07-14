"""Tests for Phase 6 — LLM Extraction (Mock Provider)."""

from __future__ import annotations

import pytest

from receiptocr.config import ReceiptConfig
from receiptocr.llm.base import LLMProvider
from receiptocr.llm.mock_provider import MockLLMProvider
from receiptocr.models.receipt import OCRTextBlock, ReceiptStructure


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _block(text: str, x1: float = 0.0, y1: float = 0.0, x2: float = 50.0, y2: float = 20.0) -> OCRTextBlock:
    return OCRTextBlock(
        text=text, confidence=0.9,
        bbox=[x1, y1, x2, y1, x2, y2, x1, y2],
    )


def _make_receipt_structure() -> ReceiptStructure:
    """A realistic receipt structure for testing."""
    return ReceiptStructure(
        rows=[
            [_block("CARREFOUR MARKET", 10, 10, 200, 30)],
            [_block("ISTANBUL TURKEY", 10, 35, 180, 55)],
            [_block("Date: 2024-01-15", 10, 60, 150, 80)],
            [_block("Milk 35.00", 10, 100, 100, 120)],
            [_block("Bread 20.00", 10, 120, 100, 140)],
            [_block("Cheese 45.00", 10, 140, 100, 160)],
            [_block("SUBTOTAL: 100.00", 10, 200, 150, 220)],
            [_block("TAX (KDV): 10.00", 10, 220, 150, 240)],
            [_block("TOTAL: 110.00", 10, 240, 150, 260)],
        ],
        merchant_section=[
            _block("CARREFOUR MARKET", 10, 10, 200, 30),
            _block("ISTANBUL TURKEY", 10, 35, 180, 55),
        ],
        items_section=[
            [_block("Milk 35.00", 10, 100, 100, 120)],
            [_block("Bread 20.00", 10, 120, 100, 140)],
            [_block("Cheese 45.00", 10, 140, 100, 160)],
        ],
        totals_section=[
            _block("SUBTOTAL: 100.00", 10, 200, 150, 220),
            _block("TAX (KDV): 10.00", 10, 220, 150, 240),
            _block("TOTAL: 110.00", 10, 240, 150, 260),
        ],
        date_section=[
            _block("Date: 2024-01-15", 10, 60, 150, 80),
        ],
    )


# ---------------------------------------------------------------------------
# LLMProvider ABC tests
# ---------------------------------------------------------------------------


class TestLLMProviderABC:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            LLMProvider()  # type: ignore[abstract]

    def test_has_extract_method(self):
        assert hasattr(LLMProvider, "extract")


# ---------------------------------------------------------------------------
# MockLLMProvider tests
# ---------------------------------------------------------------------------


class TestMockLLMProvider:
    def setup_method(self):
        self.provider = MockLLMProvider()
        self.config = ReceiptConfig()

    def test_name(self):
        assert self.provider.name == "mock"

    def test_extract_returns_dict(self):
        structure = _make_receipt_structure()
        result = self.provider.extract(structure, self.config)
        assert isinstance(result, dict)

    def test_extract_merchant(self):
        structure = _make_receipt_structure()
        result = self.provider.extract(structure, self.config)
        assert result["merchant"] == "CARREFOUR MARKET"

    def test_extract_date(self):
        structure = _make_receipt_structure()
        result = self.provider.extract(structure, self.config)
        assert result["date"] is not None
        assert "2024" in result["date"]

    def test_extract_total(self):
        structure = _make_receipt_structure()
        result = self.provider.extract(structure, self.config)
        assert result["total"] == pytest.approx(110.0)

    def test_extract_subtotal(self):
        structure = _make_receipt_structure()
        result = self.provider.extract(structure, self.config)
        assert result["subtotal"] == pytest.approx(100.0)

    def test_extract_tax(self):
        structure = _make_receipt_structure()
        result = self.provider.extract(structure, self.config)
        assert result["tax"] == pytest.approx(10.0)

    def test_extract_items(self):
        structure = _make_receipt_structure()
        result = self.provider.extract(structure, self.config)
        assert len(result["items"]) == 3
        assert result["items"][0]["name"] == "Milk"
        assert result["items"][0]["total_price"] == pytest.approx(35.0)

    def test_extract_currency_try(self):
        """Currency TRY should be detected from totals section."""
        structure = ReceiptStructure(
            rows=[[_block("TOTAL: 50.00 TRY", 10, 100, 150, 120)]],
            totals_section=[_block("TOTAL: 50.00 TRY", 10, 100, 150, 120)],
        )
        result = self.provider.extract(structure, self.config)
        assert result["currency"] == "TRY"

    def test_extract_currency_usd(self):
        structure = ReceiptStructure(
            rows=[[_block("TOTAL: $50.00 USD", 10, 100, 150, 120)]],
            totals_section=[_block("TOTAL: $50.00 USD", 10, 100, 150, 120)],
        )
        result = self.provider.extract(structure, self.config)
        assert result["currency"] == "USD"

    def test_extract_payment_method(self):
        structure = ReceiptStructure(
            rows=[[_block("PAID BY VISA", 10, 300, 150, 320)]],
            totals_section=[_block("PAID BY VISA", 10, 300, 150, 320)],
        )
        result = self.provider.extract(structure, self.config)
        assert result["payment_method"] == "PAID BY VISA"

    def test_extract_discount(self):
        structure = ReceiptStructure(
            rows=[[_block("DISCOUNT: -5.00", 10, 250, 150, 270)]],
            totals_section=[_block("DISCOUNT: -5.00", 10, 250, 150, 270)],
        )
        result = self.provider.extract(structure, self.config)
        assert result["discount"] == pytest.approx(-5.0)

    def test_empty_structure(self):
        structure = ReceiptStructure()
        result = self.provider.extract(structure, self.config)
        assert result["merchant"] is None
        assert result["total"] is None
        assert result["items"] == []

    def test_items_with_comma_decimal(self):
        """European-style prices with comma as decimal separator."""
        structure = ReceiptStructure(
            items_section=[
                [_block("Milk 3,50", 10, 100, 100, 120)],
            ],
        )
        result = self.provider.extract(structure, self.config)
        assert len(result["items"]) == 1
        assert result["items"][0]["total_price"] == pytest.approx(3.5)

    def test_items_without_price(self):
        """Items that don't have a price pattern should just have name."""
        structure = ReceiptStructure(
            items_section=[
                [_block("Milk", 10, 100, 50, 120)],
            ],
        )
        result = self.provider.extract(structure, self.config)
        assert len(result["items"]) == 1
        assert result["items"][0]["name"] == "Milk"
        assert result["items"][0].get("total_price") is None
