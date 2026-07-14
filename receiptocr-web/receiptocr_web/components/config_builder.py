"""Convert web form data into ReceiptOCR configuration."""

from __future__ import annotations

from receiptocr.config import PreprocessConfig, ReceiptConfig, ValidationConfig


def build_receipt_config(
    provider: str = "mock",
    llm_provider: str | None = None,
    llm_model: str | None = None,
    auto_rotate: bool = True,
    deskew: bool = True,
    denoise: bool = True,
    enhance_contrast: bool = True,
    crop_edges: bool = True,
    perspective_correct: bool = True,
    upscale_min_width: int = 1200,
    validation_tolerance: float = 0.02,
    confidence_threshold: float = 0.5,
    timeout: float = 60.0,
) -> ReceiptConfig:
    """Convert web form parameters into a ReceiptConfig."""
    preprocess = PreprocessConfig(
        auto_rotate=auto_rotate,
        deskew=deskew,
        denoise=denoise,
        enhance_contrast=enhance_contrast,
        crop_edges=crop_edges,
        perspective_correct=perspective_correct,
        upscale_min_width=upscale_min_width,
    )
    validation = ValidationConfig(tolerance=float(validation_tolerance))
    return ReceiptConfig(
        provider=provider,
        llm_provider=llm_provider,
        llm_model=llm_model,
        preprocess=preprocess,
        validation=validation,
        confidence_threshold=float(confidence_threshold),
        timeout=float(timeout),
    )
