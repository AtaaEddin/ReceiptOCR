"""Shared pytest fixtures for ReceiptOCR tests."""

from __future__ import annotations

import pytest
from PIL import Image

from receiptocr.config import ReceiptConfig
from receiptocr.models.receipt import OCRTextBlock


@pytest.fixture()
def sample_ocr_blocks() -> list[OCRTextBlock]:
    """A list of OCRTextBlock objects simulating a typical receipt.

    Layout::

        Carrefour              ← merchant
        2024-01-15             ← date
        Milk         35.00     ← item
        Bread        20.00     ← item
        Coffee       15.00     ← item
        Subtotal     70.00     ← subtotal
        Tax (KDV)     7.00     ← tax
        TOTAL        77.00     ← total
        VISA/MC                 ← payment
    """
    return [
        # Merchant
        OCRTextBlock(text="Carrefour", confidence=0.95, bbox=[10, 10, 200, 10, 200, 30, 10, 30]),
        # Date
        OCRTextBlock(text="2024-01-15", confidence=0.92, bbox=[10, 40, 120, 40, 120, 55, 10, 55]),
        # Items
        OCRTextBlock(text="Milk", confidence=0.97, bbox=[10, 70, 60, 70, 60, 90, 10, 90]),
        OCRTextBlock(text="35.00", confidence=0.94, bbox=[150, 70, 200, 70, 200, 90, 150, 90]),
        OCRTextBlock(text="Bread", confidence=0.96, bbox=[10, 100, 70, 100, 70, 120, 10, 120]),
        OCRTextBlock(text="20.00", confidence=0.93, bbox=[150, 100, 200, 100, 200, 120, 150, 120]),
        OCRTextBlock(text="Coffee", confidence=0.95, bbox=[10, 130, 80, 130, 80, 150, 10, 150]),
        OCRTextBlock(text="15.00", confidence=0.91, bbox=[150, 130, 200, 130, 200, 150, 150, 150]),
        # Totals
        OCRTextBlock(text="Subtotal", confidence=0.90, bbox=[10, 170, 100, 170, 100, 190, 10, 190]),
        OCRTextBlock(text="70.00", confidence=0.92, bbox=[150, 170, 200, 170, 200, 190, 150, 190]),
        OCRTextBlock(text="Tax (KDV)", confidence=0.88, bbox=[10, 200, 110, 200, 110, 220, 10, 220]),
        OCRTextBlock(text="7.00", confidence=0.89, bbox=[150, 200, 200, 200, 200, 220, 150, 220]),
        OCRTextBlock(text="TOTAL", confidence=0.96, bbox=[10, 240, 80, 240, 80, 260, 10, 260]),
        OCRTextBlock(text="77.00", confidence=0.97, bbox=[150, 240, 200, 240, 200, 260, 150, 260]),
        # Payment
        OCRTextBlock(text="VISA/MC", confidence=0.85, bbox=[10, 280, 90, 280, 90, 300, 10, 300]),
    ]


@pytest.fixture()
def mock_image() -> Image.Image:
    """A small PIL Image simulating a receipt (white background with text-like content)."""
    img = Image.new("RGB", (400, 600), color="white")
    return img


@pytest.fixture()
def sample_config() -> ReceiptConfig:
    """A ReceiptConfig using the mock LLM provider."""
    return ReceiptConfig(
        provider="mock_ocr",
        llm_provider="mock",
        llm_model=None,
    )


@pytest.fixture()
def minimal_ocr_blocks() -> list[OCRTextBlock]:
    """Minimal OCR blocks for edge-case testing."""
    return [
        OCRTextBlock(text="STORE", confidence=0.80, bbox=[10, 10, 100, 10, 100, 30, 10, 30]),
        OCRTextBlock(text="12.50", confidence=0.75, bbox=[200, 50, 280, 50, 280, 70, 200, 70]),
    ]
