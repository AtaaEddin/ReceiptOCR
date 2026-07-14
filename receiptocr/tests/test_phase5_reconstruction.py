"""Tests for Phase 5 — Receipt Reconstruction Engine."""

from __future__ import annotations

import pytest

from receiptocr.models.receipt import OCRTextBlock, ReceiptStructure
from receiptocr.reconstruction.engine import ReconstructionEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _block(text: str, x1: float, y1: float, x2: float, y2: float) -> OCRTextBlock:
    """Create an OCRTextBlock with a quad bbox."""
    return OCRTextBlock(
        text=text,
        confidence=0.9,
        bbox=[x1, y1, x2, y1, x2, y2, x1, y2],
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestReconstructionEngine:
    def setup_method(self):
        self.engine = ReconstructionEngine(row_threshold=10.0)

    def test_empty_input(self):
        result = self.engine.reconstruct([])
        assert result.rows == []
        assert result.merchant_section == []
        assert result.items_section == []
        assert result.totals_section == []
        assert result.date_section == []

    def test_row_grouping(self):
        """Blocks on the same y-line should be grouped into one row."""
        blocks = [
            _block("Milk", 10, 20, 50, 40),
            _block("35.00", 100, 22, 150, 40),  # same row as Milk
            _block("Bread", 10, 60, 50, 80),     # different row
        ]
        result = self.engine.reconstruct(blocks)
        assert len(result.rows) == 2
        assert len(result.rows[0]) == 2  # Milk + 35.00
        assert len(result.rows[1]) == 1  # Bread

    def test_row_sorting_left_to_right(self):
        """Within a row, blocks should be sorted left-to-right."""
        blocks = [
            _block("35.00", 100, 20, 150, 40),
            _block("Milk", 10, 20, 50, 40),
        ]
        result = self.engine.reconstruct(blocks)
        assert result.rows[0][0].text == "Milk"
        assert result.rows[0][1].text == "35.00"

    def test_merchant_section_detection(self):
        """First 2-3 rows should be merchant section."""
        blocks = [
            _block("CARREFOUR", 10, 10, 100, 30),
            _block("ISTANBUL", 10, 40, 80, 60),
            _block("Milk 35.00", 10, 100, 120, 120),
            _block("TOTAL 35.00", 10, 200, 120, 220),
        ]
        result = self.engine.reconstruct(blocks)
        # First 2 rows should be merchant
        merchant_texts = [b.text for b in result.merchant_section]
        assert "CARREFOUR" in merchant_texts

    def test_totals_section_detection(self):
        """Rows with TOTAL/SUBTOTAL/TAX keywords should be in totals."""
        blocks = [
            _block("Store", 10, 10, 80, 30),
            _block("Milk 35.00", 10, 100, 100, 120),
            _block("SUBTOTAL: 35.00", 10, 180, 150, 200),
            _block("TAX: 3.50", 10, 200, 100, 220),
            _block("TOTAL: 38.50", 10, 220, 120, 240),
        ]
        result = self.engine.reconstruct(blocks)
        totals_texts = [b.text for b in result.totals_section]
        assert "TOTAL: 38.50" in totals_texts
        assert "SUBTOTAL: 35.00" in totals_texts
        assert "TAX: 3.50" in totals_texts

    def test_date_section_detection(self):
        """Rows containing date patterns should be in date_section."""
        blocks = [
            _block("Store", 10, 10, 80, 30),
            _block("Date: 2024-01-15", 10, 50, 150, 70),
            _block("Milk 35.00", 10, 100, 100, 120),
        ]
        result = self.engine.reconstruct(blocks)
        date_texts = [b.text for b in result.date_section]
        assert "Date: 2024-01-15" in date_texts

    def test_date_detection_slash_format(self):
        """Date with slash format should also be detected."""
        blocks = [
            _block("15/01/2024", 10, 50, 100, 70),
        ]
        result = self.engine.reconstruct(blocks)
        assert len(result.date_section) == 1

    def test_items_section_detection(self):
        """Middle rows with price patterns should be items."""
        blocks = [
            _block("Store", 10, 10, 80, 30),       # merchant
            _block("Address", 10, 35, 80, 55),      # merchant
            _block("Milk 35.00", 10, 100, 100, 120), # item (price pattern)
            _block("Bread 20.00", 10, 120, 100, 140),# item
            _block("TOTAL: 55.00", 10, 200, 120, 220),# total
        ]
        result = self.engine.reconstruct(blocks)
        items_texts = [" ".join(b.text for b in row) for row in result.items_section]
        # At least one items row should contain a price
        assert any("35.00" in t or "20.00" in t for t in items_texts)

    def test_single_block(self):
        blocks = [_block("Hello", 10, 10, 50, 30)]
        result = self.engine.reconstruct(blocks)
        assert len(result.rows) == 1
        assert result.rows[0][0].text == "Hello"

    def test_custom_row_threshold(self):
        """Larger threshold should merge more blocks into rows."""
        engine = ReconstructionEngine(row_threshold=50.0)
        blocks = [
            _block("Line1", 10, 20, 50, 40),
            _block("Line2", 10, 60, 50, 80),  # 40px gap
        ]
        result = engine.reconstruct(blocks)
        # With threshold=50, these should be in the same row
        assert len(result.rows) == 1
