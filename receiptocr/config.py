"""Configuration models for the ReceiptOCR pipeline.

All configuration is expressed through pydantic models so that
validation, serialisation, and defaults are handled in one place.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PreprocessConfig(BaseModel):
    """Controls which preprocessing steps are applied."""

    auto_rotate: bool = True
    deskew: bool = True
    denoise: bool = True
    enhance_contrast: bool = True
    crop_edges: bool = True
    perspective_correct: bool = True
    upscale_min_width: int = 1200


class ValidationConfig(BaseModel):
    """Parameters for the rule-based validation engine."""

    tolerance: float = Field(default=0.02, description="Relative tolerance for monetary approx checks")


class ReceiptConfig(BaseModel):
    """Top-level configuration for a ReceiptOCR pipeline run.

    Examples::

        config = ReceiptConfig(provider="paddle")
        config = ReceiptConfig(
            provider="tesseract",
            llm_provider="openai",
            llm_model="gpt-4o",
        )
    """

    # --- providers -----------------------------------------------------------
    provider: str = "paddle"
    llm_provider: str | None = None
    llm_model: str | None = None

    # --- sub-configs ---------------------------------------------------------
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)

    # --- thresholds / limits -------------------------------------------------
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    timeout: float = Field(default=60.0, gt=0, description="Seconds before a stage times out")

    # --- extra provider-specific settings ------------------------------------
    provider_options: dict[str, Any] = Field(default_factory=dict)
    llm_options: dict[str, Any] = Field(default_factory=dict)
