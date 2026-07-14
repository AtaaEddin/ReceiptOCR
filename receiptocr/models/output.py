"""Pipeline output models.

These models wrap the final result delivered to the caller.
They include validation status, timing information, and raw OCR
metadata so nothing is lost.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from receiptocr.models.receipt import ReceiptData


class ValidationResult(BaseModel):
    """Outcome of the rule-based validation engine."""

    passed: bool
    rules: dict[str, bool | str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class TimingInfo(BaseModel):
    """Records how long a single pipeline stage took."""

    stage: str
    duration_ms: float
    success: bool
    error: str | None = None


class OCRMetadata(BaseModel):
    """Metadata about the OCR pass that produced the text."""

    provider: str
    provider_version: str | None = None
    raw_output: Any = None
    normalized_count: int = 0


class ReceiptOutput(BaseModel):
    """The top-level object returned by the pipeline.

    Includes a ``schema_version`` so that callers can handle
    backward-compatible evolution of the output shape.
    """

    schema_version: str = "1.0.0"
    receipt: ReceiptData
    validation: ValidationResult
    ocr: OCRMetadata
    metadata: dict[str, Any] = Field(default_factory=dict)
    timings: list[TimingInfo] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
