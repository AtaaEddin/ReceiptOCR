"""Core receipt data models.

These are the canonical shapes that flow through the pipeline.
Every stage returns or consumes these objects — never
provider-specific or framework-specific types.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class OCRTextBlock(BaseModel):
    """A single piece of text recognised by an OCR provider.

    ``bbox`` is ``[x1, y1, x2, y2, x3, y3, x4, y4]`` (quad) when
    available, or ``None`` when the provider does not supply geometry.
    """

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[float] | None = None


class LineItem(BaseModel):
    """One purchased item / line on the receipt."""

    name: str | None = None
    quantity: int | None = None
    unit_price: float | None = None
    total_price: float | None = None
    raw_text: str | None = None


class FieldConfidence(BaseModel):
    """A receipt field together with its provenance and confidence score.

    ``source`` is one of ``"ocr"``, ``"llm"``, ``"computed"``, or ``"null"``.
    """

    value: Any = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: str = Field(default="null")
    original_value: Any = None

    model_config = {"extra": "forbid"}


class ReceiptData(BaseModel):
    """The structured, validated representation of a receipt."""

    merchant: FieldConfidence | None = None
    address: FieldConfidence | None = None
    date: FieldConfidence | None = None
    time: FieldConfidence | None = None
    currency: FieldConfidence | None = None
    subtotal: FieldConfidence | None = None
    tax: FieldConfidence | None = None
    tax_rate: FieldConfidence | None = None
    total: FieldConfidence | None = None
    payment_method: FieldConfidence | None = None
    items: list[LineItem] = Field(default_factory=list)
    tips: FieldConfidence | None = None
    discount: FieldConfidence | None = None
    receipt_number: FieldConfidence | None = None


class ReceiptStructure(BaseModel):
    """Spatially reconstructed receipt layout produced by the reconstruction stage.

    Groups raw OCR blocks into logical regions so that downstream
    extraction and validation can reason about document layout.
    """

    rows: list[list[OCRTextBlock]] = Field(default_factory=list)
    merchant_section: list[OCRTextBlock] = Field(default_factory=list)
    items_section: list[list[OCRTextBlock]] = Field(default_factory=list)
    totals_section: list[OCRTextBlock] = Field(default_factory=list)
    date_section: list[OCRTextBlock] = Field(default_factory=list)
