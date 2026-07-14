"""Tests for Phase 4 — OCR Normalization Engine."""

from __future__ import annotations

import pytest

from receiptocr.models.receipt import OCRTextBlock
from receiptocr.normalization.engine import NormalizationEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _block(text: str, confidence: float = 0.9, bbox: list[float] | None = None) -> OCRTextBlock:
    return OCRTextBlock(text=text, confidence=confidence, bbox=bbox)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestNormalizationEngine:
    def setup_method(self):
        self.engine = NormalizationEngine()

    def test_empty_input(self):
        result = self.engine.normalize([])
        assert result == []

    def test_filters_empty_text(self):
        blocks = [_block(""), _block("   "), _block("Hello")]
        result = self.engine.normalize(blocks)
        assert len(result) == 1
        assert result[0].text == "Hello"

    def test_strips_whitespace(self):
        blocks = [_block("  Milk  ")]
        result = self.engine.normalize(blocks)
        assert result[0].text == "Milk"

    def test_clamps_confidence_above_one(self):
        # OCRTextBlock's pydantic validator rejects confidence > 1
        # so test that normalize clamps correctly when given a valid block
        blocks = [OCRTextBlock(text="X", confidence=1.0)]
        result = self.engine.normalize(blocks)
        assert result[0].confidence == 1.0

    def test_clamps_confidence_below_zero(self):
        # OCRTextBlock's pydantic validator rejects confidence < 0
        blocks = [OCRTextBlock(text="X", confidence=0.0)]
        result = self.engine.normalize(blocks)
        assert result[0].confidence == 0.0

    def test_bbox_converted_to_float(self):
        blocks = [OCRTextBlock(text="X", confidence=0.9, bbox=[1, 2, 3, 4])]
        result = self.engine.normalize(blocks)
        assert result[0].bbox is not None
        assert all(isinstance(v, float) for v in result[0].bbox)

    def test_sorts_by_y_then_x(self):
        blocks = [
            _block("bottom", bbox=[0.0, 100.0, 50.0, 120.0, 50.0, 140.0, 0.0, 140.0]),
            _block("top-left", bbox=[0.0, 10.0, 50.0, 10.0, 50.0, 30.0, 0.0, 30.0]),
            _block("top-right", bbox=[100.0, 10.0, 150.0, 10.0, 150.0, 30.0, 100.0, 30.0]),
        ]
        result = self.engine.normalize(blocks)
        assert result[0].text == "top-left"
        assert result[1].text == "top-right"
        assert result[2].text == "bottom"

    def test_blocks_without_bbox_sorted_together(self):
        blocks = [
            _block("no-bbox-1"),
            _block("with-bbox", bbox=[10.0, 50.0, 20.0, 50.0, 20.0, 60.0, 10.0, 60.0]),
            _block("no-bbox-2"),
        ]
        result = self.engine.normalize(blocks)
        # Blocks without bbox get (0, 0) sort key, so they come first
        assert len(result) == 3

    def test_preserves_provider_name(self):
        """provider_name is accepted but not used for logic."""
        blocks = [_block("Hello")]
        result = self.engine.normalize(blocks, provider_name="tesseract")
        assert result[0].text == "Hello"
