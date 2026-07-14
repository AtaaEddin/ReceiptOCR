"""Pytest fixtures for ReceiptOCR Web tests."""

from __future__ import annotations

from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from receiptocr.models.output import OCRMetadata, ReceiptOutput, TimingInfo, ValidationResult
from receiptocr.models.receipt import FieldConfidence, LineItem, ReceiptData

# ---------------------------------------------------------------------------
# Sample receipt output
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_receipt_data() -> ReceiptData:
    """A realistic receipt data object for testing."""
    return ReceiptData(
        merchant=FieldConfidence(
            value="Carrefour", confidence=0.95, source="llm", original_value="Carrefour"
        ),
        address=FieldConfidence(value="Istanbul, Turkey", confidence=0.7, source="llm"),
        date=FieldConfidence(value="2024-03-15", confidence=0.9, source="llm"),
        time=FieldConfidence(value="14:30", confidence=0.85, source="llm"),
        currency=FieldConfidence(value="TRY", confidence=0.98, source="llm"),
        subtotal=FieldConfidence(value=85.50, confidence=0.92, source="llm"),
        tax=FieldConfidence(value=15.39, confidence=0.90, source="llm"),
        total=FieldConfidence(value=100.89, confidence=0.95, source="llm"),
        payment_method=FieldConfidence(value="Credit Card", confidence=0.80, source="llm"),
        items=[
            LineItem(name="Milk", quantity=2, unit_price=12.50, total_price=25.00),
            LineItem(name="Bread", quantity=1, unit_price=8.50, total_price=8.50),
            LineItem(name="Cheese", quantity=1, unit_price=35.00, total_price=35.00),
            LineItem(name="Apples", quantity=3, unit_price=5.00, total_price=17.00),
        ],
    )


@pytest.fixture
def sample_output(sample_receipt_data: ReceiptData) -> ReceiptOutput:
    """A complete ReceiptOutput for testing."""
    return ReceiptOutput(
        schema_version="1.0.0",
        receipt=sample_receipt_data,
        validation=ValidationResult(
            passed=True,
            rules={
                "total_present": True,
                "subtotal_tax_sum": True,
                "items_sum_match": True,
                "prices_non_negative": True,
                "quantities_positive": True,
                "date_valid": True,
                "currency_valid": True,
            },
            warnings=[],
        ),
        ocr=OCRMetadata(
            provider="mock",
            provider_version="1.0.0",
            normalized_count=25,
        ),
        metadata={
            "processing_id": "test-123",
            "input_type": "image:.jpg",
            "image_dimensions": {"width": 800, "height": 1200, "mode": "RGB"},
        },
        timings=[
            TimingInfo(stage="load_image", duration_ms=12.5, success=True),
            TimingInfo(stage="preprocess", duration_ms=45.2, success=True),
            TimingInfo(stage="ocr", duration_ms=320.0, success=True),
            TimingInfo(stage="normalization", duration_ms=8.1, success=True),
            TimingInfo(stage="reconstruction", duration_ms=5.3, success=True),
            TimingInfo(stage="llm_extraction", duration_ms=150.0, success=True),
            TimingInfo(stage="validation", duration_ms=2.0, success=True),
            TimingInfo(stage="confidence", duration_ms=1.5, success=True),
        ],
        errors=[],
    )


# ---------------------------------------------------------------------------
# Sample config params
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_config_params() -> dict[str, Any]:
    """Default form parameters matching ReceiptConfig defaults."""
    return {
        "provider": "mock",
        "llm_provider": "",
        "llm_model": "",
        "auto_rotate": True,
        "deskew": True,
        "denoise": True,
        "enhance_contrast": True,
        "crop_edges": True,
        "perspective_correct": True,
        "upscale_min_width": 1200,
        "validation_tolerance": 0.02,
        "confidence_threshold": 0.5,
        "timeout": 60.0,
    }


# ---------------------------------------------------------------------------
# Test client
# ---------------------------------------------------------------------------


@pytest.fixture
async def client():
    """Async test client for the FastAPI app."""
    from receiptocr_web.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
