"""Main pipeline orchestrator.

Coordinates every stage of receipt processing — from raw image input
through preprocessing, OCR, reconstruction, AI extraction, validation,
and confidence scoring — into a single :class:`ReceiptOutput`.

Every stage is individually guarded so that a failure in one step
degrades gracefully rather than aborting the entire run (coding
standard #10).
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import IO, Any

from PIL import Image

from receiptocr.confidence.engine import ConfidenceEngine
from receiptocr.config import ReceiptConfig
from receiptocr.llm.base import LLMProvider
from receiptocr.models.output import (
    OCRMetadata,
    ReceiptOutput,
    TimingInfo,
    ValidationResult,
)
from receiptocr.models.receipt import (
    FieldConfidence,
    LineItem,
    ReceiptData,
    ReceiptStructure,
)
from receiptocr.normalization.engine import NormalizationEngine
from receiptocr.preprocess.engine import PreprocessEngine
from receiptocr.providers.base import OCRProvider
from receiptocr.reconstruction.engine import ReconstructionEngine
from receiptocr.utils.helpers import generate_processing_id, normalize_image_path
from receiptocr.validators.receipt_validator import ReceiptValidator


def _timed(label: str) -> tuple[dict[str, Any], float]:
    """Return a mutable dict for accumulating errors and the start time."""
    return {}, time.perf_counter()


def _finish(
    label: str,
    state: dict[str, Any],
    start: float,
) -> TimingInfo:
    """Build a TimingInfo from the accumulated state."""
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    error = state.get("error")
    return TimingInfo(
        stage=label,
        duration_ms=elapsed_ms,
        success=error is None,
        error=error,
    )


class ReceiptPipeline:
    """Full pipeline orchestrator.

    Parameters
    ----------
    config:
        Pipeline configuration.  Uses sensible defaults when omitted.

    Examples
    --------
    ::

        pipeline = ReceiptPipeline(ReceiptConfig(provider="paddle"))
        output = pipeline.process("receipt.jpg")
    """

    def __init__(self, config: ReceiptConfig | None = None) -> None:
        self.config = config or ReceiptConfig()
        self.preprocess_engine = PreprocessEngine(self.config.preprocess)
        self.normalization_engine = NormalizationEngine()
        self.reconstruction_engine = ReconstructionEngine()
        self.confidence_engine = ConfidenceEngine()
        self.validator = ReceiptValidator(self.config.validation.tolerance)

    def process(
        self,
        source: str | Path | bytes | IO[bytes] | Image.Image,
        provider_name: str | None = None,
    ) -> ReceiptOutput:
        """Run the full pipeline and return :class:`ReceiptOutput`.

        Steps
        -----
        1. Load image from *source*.
        2. Preprocess image.
        3. OCR (create provider, call ``recognize``).
        4. Normalize OCR output.
        5. Reconstruct receipt structure.
        6. Extract with LLM (create LLM provider, call ``extract``).
        7. Validate receipt data.
        8. Compute confidence scores.
        9. Assemble :class:`ReceiptOutput` with timings, metadata, errors.

        Every step is individually guarded — a failure is logged into
        ``errors`` and the pipeline continues with whatever data is
        available.
        """
        timings: list[TimingInfo] = []
        errors: list[str] = []
        processing_id = generate_processing_id()

        # Accumulators shared across stages
        image: Image.Image | None = None
        preprocessed_image: Image.Image | None = None
        raw_ocr_blocks: list[OCRTextBlock] = []
        provider_name_actual = provider_name or self.config.provider
        ocr_metadata = OCRMetadata(provider=provider_name_actual)
        normalized_blocks: list[OCRTextBlock] = []
        receipt_structure = ReceiptStructure()
        extracted_data: dict[str, Any] = {}
        receipt_data = ReceiptData()
        validation_result = ValidationResult(passed=False, rules={}, warnings=["validation not run"])

        # Metadata accumulator
        metadata: dict[str, Any] = {
            "processing_id": processing_id,
            "input_type": type(source).__name__,
            "image_dimensions": None,
        }

        # ------------------------------------------------------------------
        # Step 1: Load image
        # ------------------------------------------------------------------
        state, start = _timed("load_image")
        try:
            image = normalize_image_path(source)
            metadata["image_dimensions"] = {
                "width": image.size[0],
                "height": image.size[1],
                "mode": image.mode,
            }
            metadata["input_type"] = _classify_input(source)
        except Exception as exc:
            state["error"] = f"Image load failed: {exc}"
            errors.append(state["error"])
        timings.append(_finish("load_image", state, start))

        if image is None:
            # Cannot proceed without an image
            return self._build_output(
                receipt_data=receipt_data,
                validation_result=validation_result,
                ocr_metadata=ocr_metadata,
                metadata=metadata,
                timings=timings,
                errors=errors,
            )

        # ------------------------------------------------------------------
        # Step 2: Preprocess
        # ------------------------------------------------------------------
        state, start = _timed("preprocess")
        try:
            preprocessed_image = self.preprocess_engine.process(image)
        except Exception as exc:
            state["error"] = f"Preprocessing failed: {exc}"
            errors.append(state["error"])
            preprocessed_image = image  # fallback to original
        timings.append(_finish("preprocess", state, start))

        # ------------------------------------------------------------------
        # Step 3: OCR
        # ------------------------------------------------------------------
        state, start = _timed("ocr")
        ocr_provider = None
        try:
            ocr_provider = OCRProvider.create(provider_name_actual)
        except (KeyError, Exception) as exc:
            state["error"] = f"OCR provider '{provider_name_actual}' unavailable: {exc}"
            errors.append(state["error"])
        if ocr_provider is not None:
            try:
                raw_ocr_blocks = ocr_provider.recognize(preprocessed_image)
                ocr_metadata = OCRMetadata(
                    provider=ocr_provider.name,
                    provider_version=ocr_provider.version,
                    raw_output=raw_ocr_blocks,
                    normalized_count=len(raw_ocr_blocks),
                )
            except Exception as exc:
                state["error"] = f"OCR recognition failed: {exc}"
                errors.append(state["error"])
        timings.append(_finish("ocr", state, start))

        # ------------------------------------------------------------------
        # Step 4: Normalize
        # ------------------------------------------------------------------
        state, start = _timed("normalization")
        try:
            normalized_blocks = self.normalization_engine.normalize(
                raw_ocr_blocks,  # type: ignore[arg-type]
                provider_name=provider_name_actual,
            )
        except Exception as exc:
            state["error"] = f"Normalization failed: {exc}"
            errors.append(state["error"])
        timings.append(_finish("normalization", state, start))

        # ------------------------------------------------------------------
        # Step 5: Reconstruct
        # ------------------------------------------------------------------
        state, start = _timed("reconstruction")
        try:
            receipt_structure = self.reconstruction_engine.reconstruct(
                normalized_blocks,  # type: ignore[arg-type]
            )
        except Exception as exc:
            state["error"] = f"Reconstruction failed: {exc}"
            errors.append(state["error"])
        timings.append(_finish("reconstruction", state, start))

        # ------------------------------------------------------------------
        # Step 6: LLM extraction
        # ------------------------------------------------------------------
        state, start = _timed("llm_extraction")
        llm_name = self.config.llm_provider or "mock"
        llm_provider = None
        try:
            llm_provider = LLMProvider.create(llm_name)
        except (KeyError, Exception) as exc:
            state["error"] = f"LLM provider '{llm_name}' unavailable: {exc}"
            errors.append(state["error"])
        if llm_provider is not None:
            try:
                extracted_data = llm_provider.extract(receipt_structure, self.config)
            except Exception as exc:
                state["error"] = f"LLM extraction failed: {exc}"
                errors.append(state["error"])
        timings.append(_finish("llm_extraction", state, start))

        # ------------------------------------------------------------------
        # Step 6.5: Convert extracted dict → ReceiptData
        # ------------------------------------------------------------------
        if extracted_data:
            receipt_data = _dict_to_receipt_data(extracted_data)

        # ------------------------------------------------------------------
        # Step 7: Validate
        # ------------------------------------------------------------------
        state, start = _timed("validation")
        try:
            validation_result = self.validator.validate(receipt_data)
        except Exception as exc:
            state["error"] = f"Validation failed: {exc}"
            errors.append(state["error"])
        timings.append(_finish("validation", state, start))

        # ------------------------------------------------------------------
        # Step 8: Confidence scoring
        # ------------------------------------------------------------------
        state, start = _timed("confidence")
        try:
            receipt_data = self.confidence_engine.compute(receipt_data, validation_result)
        except Exception as exc:
            state["error"] = f"Confidence scoring failed: {exc}"
            errors.append(state["error"])
        timings.append(_finish("confidence", state, start))

        # ------------------------------------------------------------------
        # Step 9: Assemble output
        # ------------------------------------------------------------------
        return self._build_output(
            receipt_data=receipt_data,
            validation_result=validation_result,
            ocr_metadata=ocr_metadata,
            metadata=metadata,
            timings=timings,
            errors=errors,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_output(
        self,
        receipt_data: ReceiptData,
        validation_result: ValidationResult,
        ocr_metadata: OCRMetadata,
        metadata: dict[str, Any],
        timings: list[TimingInfo],
        errors: list[str],
    ) -> ReceiptOutput:
        """Assemble the final :class:`ReceiptOutput`."""
        return ReceiptOutput(
            schema_version="1.0.0",
            receipt=receipt_data,
            validation=validation_result,
            ocr=ocr_metadata,
            metadata=metadata,
            timings=timings,
            errors=errors,
        )


# ======================================================================
# Module-level helpers
# ======================================================================


def _classify_input(source: Any) -> str:
    """Return a human-readable label for the input type."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return "pdf"
        return f"image:{suffix or 'unknown'}"
    if isinstance(source, bytes):
        return "bytes"
    if isinstance(source, Image.Image):
        return "pil_image"
    if hasattr(source, "read"):
        return "fileobj"
    return type(source).__name__


def _dict_to_receipt_data(data: dict[str, Any]) -> ReceiptData:
    """Convert a flat LLM-extraction dictionary to a :class:`ReceiptData`.

    Each scalar field is wrapped in a :class:`FieldConfidence` with
    ``source="llm"`` so the confidence engine can reason about provenance.
    """
    fc_fields = {
        "merchant",
        "address",
        "date",
        "time",
        "currency",
        "subtotal",
        "tax",
        "tax_rate",
        "total",
        "payment_method",
        "tips",
        "discount",
        "receipt_number",
    }

    kwargs: dict[str, Any] = {}

    for key in fc_fields:
        val = data.get(key)
        if val is not None:
            kwargs[key] = FieldConfidence(
                value=val,
                confidence=0.5,  # default LLM confidence; confidence engine adjusts
                source="llm",
                original_value=val,  # traceability: preserve original
            )

    # Items → list[LineItem]
    raw_items = data.get("items", [])
    items: list[LineItem] = []
    for raw in raw_items:
        if isinstance(raw, dict):
            items.append(
                LineItem(
                    name=raw.get("name"),
                    quantity=raw.get("quantity"),
                    unit_price=raw.get("unit_price"),
                    total_price=raw.get("total_price"),
                    raw_text=raw.get("raw_text"),
                )
            )
        elif isinstance(raw, str):
            items.append(LineItem(name=raw, raw_text=raw))
    kwargs["items"] = items

    return ReceiptData(**kwargs)
