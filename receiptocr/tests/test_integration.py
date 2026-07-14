"""Integration tests for the full ReceiptOCR pipeline.

These tests exercise the end-to-end flow using mock providers and
fixtures so that no external dependencies (PaddleOCR, Tesseract,
real LLMs) are required.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from receiptocr import ReceiptConfig, ReceiptOCR, extract
from receiptocr.confidence.engine import ConfidenceEngine
from receiptocr.config import PreprocessConfig, ValidationConfig
from receiptocr.llm.base import LLMProvider
from receiptocr.llm.mock_provider import MockLLMProvider
from receiptocr.models.output import (
    OCRMetadata,
    ReceiptOutput,
    TimingInfo,
    ValidationResult,
)
from receiptocr.models.receipt import (
    FieldConfidence,
    LineItem,
    OCRTextBlock,
    ReceiptData,
    ReceiptStructure,
)
from receiptocr.normalization.engine import NormalizationEngine
from receiptocr.pipeline.engine import ReceiptPipeline, _dict_to_receipt_data
from receiptocr.providers.base import OCRProvider
from receiptocr.reconstruction.engine import ReconstructionEngine
from receiptocr.validators.receipt_validator import ReceiptValidator


# ======================================================================
# Helper: Mock OCR Provider
# ======================================================================


@OCRProvider.register("mock_ocr")
class MockOCRProvider(OCRProvider):
    """Test-only OCR provider that returns pre-configured blocks."""

    def __init__(self, blocks: list[OCRTextBlock] | None = None, **kwargs) -> None:  # type: ignore[override]
        self._blocks = blocks or []

    @property
    def name(self) -> str:  # noqa: D401
        return "mock_ocr"

    def recognize(self, image: Image.Image) -> list[OCRTextBlock]:
        return self._blocks


# ======================================================================
# Fixtures
# ======================================================================


@pytest.fixture()
def mock_ocr_blocks() -> list[OCRTextBlock]:
    """Simulate a complete receipt via OCR blocks."""
    return [
        OCRTextBlock(text="Carrefour", confidence=0.95, bbox=[10, 10, 200, 10, 200, 30, 10, 30]),
        OCRTextBlock(text="TRY", confidence=0.88, bbox=[220, 10, 270, 10, 270, 30, 220, 30]),
        OCRTextBlock(text="2024-01-15", confidence=0.92, bbox=[10, 40, 120, 40, 120, 55, 10, 55]),
        OCRTextBlock(text="Milk", confidence=0.97, bbox=[10, 70, 60, 70, 60, 90, 10, 90]),
        OCRTextBlock(text="35.00", confidence=0.94, bbox=[150, 70, 200, 70, 200, 90, 150, 90]),
        OCRTextBlock(text="Bread", confidence=0.96, bbox=[10, 100, 70, 100, 70, 120, 10, 120]),
        OCRTextBlock(text="20.00", confidence=0.93, bbox=[150, 100, 200, 100, 200, 120, 150, 120]),
        OCRTextBlock(text="Coffee", confidence=0.95, bbox=[10, 130, 80, 130, 80, 150, 10, 150]),
        OCRTextBlock(text="15.00", confidence=0.91, bbox=[150, 130, 200, 130, 200, 150, 150, 150]),
        OCRTextBlock(text="Subtotal", confidence=0.90, bbox=[10, 170, 100, 170, 100, 190, 10, 190]),
        OCRTextBlock(text="70.00", confidence=0.92, bbox=[150, 170, 200, 170, 200, 190, 150, 190]),
        OCRTextBlock(text="Tax (KDV)", confidence=0.88, bbox=[10, 200, 110, 200, 110, 220, 10, 220]),
        OCRTextBlock(text="7.00", confidence=0.89, bbox=[150, 200, 200, 200, 200, 220, 150, 220]),
        OCRTextBlock(text="TOTAL", confidence=0.96, bbox=[10, 240, 80, 240, 80, 260, 10, 260]),
        OCRTextBlock(text="77.00", confidence=0.97, bbox=[150, 240, 200, 240, 200, 260, 150, 260]),
        OCRTextBlock(text="VISA/MC", confidence=0.85, bbox=[10, 280, 90, 280, 90, 300, 10, 300]),
    ]


@pytest.fixture()
def empty_ocr_blocks() -> list[OCRTextBlock]:
    return []


@pytest.fixture()
def config_with_mock() -> ReceiptConfig:
    """Config wired to use mock OCR and mock LLM providers."""
    return ReceiptConfig(
        provider="mock_ocr",
        llm_provider="mock",
    )


@pytest.fixture()
def patch_mock_ocr(mock_ocr_blocks: list[OCRTextBlock]):
    """Context-manager patch that makes MockOCRProvider return our blocks."""
    original_init = MockOCRProvider.__init__

    def patched_init(self, blocks=None, **kwargs):
        self._blocks = mock_ocr_blocks

    with patch.object(MockOCRProvider, "__init__", patched_init):
        yield


# ======================================================================
# Test: Pipeline with mock OCR
# ======================================================================


class TestReceiptPipelineWithMock:
    """End-to-end pipeline tests using the mock OCR provider."""

    def test_full_pipeline_returns_output(
        self, config_with_mock: ReceiptConfig, mock_image: Image.Image
    ):
        pipeline = ReceiptPipeline(config_with_mock)
        output = pipeline.process(mock_image)

        assert isinstance(output, ReceiptOutput)
        assert output.schema_version == "1.0.0"
        assert isinstance(output.receipt, ReceiptData)
        assert isinstance(output.validation, ValidationResult)
        assert isinstance(output.ocr, OCRMetadata)

    def test_output_has_timings(self, config_with_mock: ReceiptConfig, mock_image: Image.Image):
        pipeline = ReceiptPipeline(config_with_mock)
        output = pipeline.process(mock_image)

        assert len(output.timings) >= 6  # at least load, preprocess, ocr, norm, recon, llm, val, conf
        stages = [t.stage for t in output.timings]
        assert "load_image" in stages
        assert "ocr" in stages
        assert "validation" in stages
        assert "confidence" in stages

    def test_output_has_metadata(self, config_with_mock: ReceiptConfig, mock_image: Image.Image):
        pipeline = ReceiptPipeline(config_with_mock)
        output = pipeline.process(mock_image)

        assert "processing_id" in output.metadata
        assert "image_dimensions" in output.metadata
        assert output.metadata["image_dimensions"]["width"] == 400
        assert output.metadata["image_dimensions"]["height"] == 600

    def test_output_has_ocr_metadata(self, config_with_mock: ReceiptConfig, mock_image: Image.Image):
        pipeline = ReceiptPipeline(config_with_mock)
        output = pipeline.process(mock_image)

        assert output.ocr.provider == "mock_ocr"

    def test_validation_runs(self, config_with_mock: ReceiptConfig, mock_image: Image.Image):
        pipeline = ReceiptPipeline(config_with_mock)
        output = pipeline.process(mock_image)

        # The mock LLM should produce a total, so validation should have run
        assert "total_exists" in output.validation.rules

    def test_confidence_engine_adjusts_null_fields(
        self, config_with_mock: ReceiptConfig, mock_image: Image.Image
    ):
        pipeline = ReceiptPipeline(config_with_mock)
        output = pipeline.process(mock_image)

        # address is not extracted by mock LLM → should have confidence 0.0
        if output.receipt.address is not None:
            assert output.receipt.address.confidence == 0.0
            assert output.receipt.address.source == "null"


# ======================================================================
# Test: Graceful degradation
# ======================================================================


class TestGracefulDegradation:
    """Verify that a failing stage doesn't crash the pipeline."""

    def test_invalid_image_source(self, config_with_mock: ReceiptConfig):
        pipeline = ReceiptPipeline(config_with_mock)
        output = pipeline.process("nonexistent_file_abc123.jpg")

        # Should not raise — pipeline returns output with errors
        assert isinstance(output, ReceiptOutput)
        assert len(output.errors) > 0
        assert any("Image load failed" in e for e in output.errors)
        # Timings should still record the attempt
        assert len(output.timings) >= 1

    def test_unknown_ocr_provider(self, mock_image: Image.Image):
        config = ReceiptConfig(provider="nonexistent_provider_xyz", llm_provider="mock")
        pipeline = ReceiptPipeline(config)
        output = pipeline.process(mock_image)

        assert isinstance(output, ReceiptOutput)
        assert any("unavailable" in e.lower() or "nonexistent" in e.lower() for e in output.errors)
        # Pipeline still completes with empty receipt data
        assert isinstance(output.receipt, ReceiptData)

    def test_unknown_llm_provider(self, mock_image: Image.Image, mock_ocr_blocks):
        config = ReceiptConfig(provider="mock_ocr", llm_provider="nonexistent_llm_xyz")
        pipeline = ReceiptPipeline(config)
        # Patch mock OCR to return our blocks
        original_init = MockOCRProvider.__init__
        def patched_init(self, blocks=None, **kwargs):
            self._blocks = mock_ocr_blocks
        with patch.object(MockOCRProvider, "__init__", patched_init):
            output = pipeline.process(mock_image)

        assert isinstance(output, ReceiptOutput)
        assert any("llm" in e.lower() for e in output.errors)
        # Validation should still run on empty receipt data
        assert isinstance(output.validation, ValidationResult)

    def test_empty_image_source(self, config_with_mock: ReceiptConfig):
        """An image that produces zero OCR blocks should still return valid output."""
        pipeline = ReceiptPipeline(config_with_mock)
        # Create a blank white image
        img = Image.new("RGB", (100, 50), color="white")
        output = pipeline.process(img)

        assert isinstance(output, ReceiptOutput)
        # Receipt will have mostly None fields
        assert isinstance(output.receipt, ReceiptData)


# ======================================================================
# Test: _dict_to_receipt_data conversion
# ======================================================================


class TestDictToReceiptData:
    """Test the LLM dict → ReceiptData conversion."""

    def test_full_dict(self):
        data = {
            "merchant": "Carrefour",
            "date": "2024-01-15",
            "currency": "TRY",
            "subtotal": 100.0,
            "tax": 10.0,
            "total": 110.0,
            "payment_method": "VISA",
            "items": [
                {"name": "Milk", "unit_price": 35.0, "total_price": 35.0, "raw_text": "Milk 35.00"},
                {"name": "Bread", "unit_price": 20.0, "total_price": 20.0, "raw_text": "Bread 20.00"},
            ],
        }
        result = _dict_to_receipt_data(data)

        assert isinstance(result, ReceiptData)
        assert result.merchant is not None
        assert result.merchant.value == "Carrefour"
        assert result.merchant.source == "llm"
        assert result.total.value == 110.0
        assert len(result.items) == 2
        assert result.items[0].name == "Milk"

    def test_minimal_dict(self):
        data = {"total": 50.0}
        result = _dict_to_receipt_data(data)

        assert result.total.value == 50.0
        assert result.merchant is None
        assert result.items == []

    def test_items_as_strings(self):
        data = {"items": ["Milk", "Bread"]}
        result = _dict_to_receipt_data(data)

        assert len(result.items) == 2
        assert result.items[0].name == "Milk"
        assert result.items[0].raw_text == "Milk"

    def test_empty_dict(self):
        result = _dict_to_receipt_data({})
        assert result.merchant is None
        assert result.total is None
        assert result.items == []


# ======================================================================
# Test: Normalization + Reconstruction integration
# ======================================================================


class TestNormalizationReconstruction:
    """Test normalization → reconstruction flow."""

    def test_full_flow(self, mock_ocr_blocks: list[OCRTextBlock]):
        norm = NormalizationEngine()
        recon = ReconstructionEngine()

        normalized = norm.normalize(mock_ocr_blocks, provider_name="mock_ocr")
        structure = recon.reconstruct(normalized)

        assert isinstance(structure, ReceiptStructure)
        assert len(structure.rows) > 0
        # Should detect merchant section
        assert len(structure.merchant_section) > 0
        # Should detect totals
        assert len(structure.totals_section) > 0

    def test_empty_blocks(self):
        norm = NormalizationEngine()
        recon = ReconstructionEngine()

        normalized = norm.normalize([])
        structure = recon.reconstruct(normalized)

        assert isinstance(structure, ReceiptStructure)
        assert structure.rows == []


# ======================================================================
# Test: MockLLMProvider integration
# ======================================================================


class TestMockLLMIntegration:
    """Test the mock LLM provider with real receipt structures."""

    def test_mock_llm_extracts_fields(self, mock_ocr_blocks: list[OCRTextBlock]):
        norm = NormalizationEngine()
        recon = ReconstructionEngine()

        normalized = norm.normalize(mock_ocr_blocks, provider_name="mock")
        structure = recon.reconstruct(normalized)

        config = ReceiptConfig(llm_provider="mock")
        llm = MockLLMProvider()
        result = llm.extract(structure, config)

        assert isinstance(result, dict)
        # Merchant should be extracted
        assert result.get("merchant") is not None
        # Date should be extracted
        assert result.get("date") is not None
        # Currency should be detected
        assert result.get("currency") is not None

    def test_mock_llm_empty_structure(self):
        structure = ReceiptStructure()
        config = ReceiptConfig()
        llm = MockLLMProvider()
        result = llm.extract(structure, config)

        assert result["merchant"] is None
        assert result["total"] is None
        assert result["items"] == []


# ======================================================================
# Test: Confidence engine integration
# ======================================================================


class TestConfidenceIntegration:
    """Test confidence engine with real validation results."""

    def test_adjusts_on_failed_validation(self):
        receipt = ReceiptData(
            total=FieldConfidence(value=100.0, confidence=0.8, source="llm"),
            subtotal=FieldConfidence(value=50.0, confidence=0.7, source="llm"),
            tax=FieldConfidence(value=10.0, confidence=0.6, source="llm"),
        )
        validation = ValidationResult(
            passed=False,
            rules={"subtotal_tax_sum": False, "total_exists": True},
            warnings=["subtotal + tax != total"],
        )

        engine = ConfidenceEngine()
        adjusted = engine.compute(receipt, validation)

        # total was involved in failed rule → confidence halved
        assert adjusted.total.confidence == pytest.approx(0.4, abs=0.01)
        assert adjusted.subtotal.confidence == pytest.approx(0.35, abs=0.01)

    def test_null_field_confidence_zero(self):
        receipt = ReceiptData(
            merchant=FieldConfidence(value=None, confidence=0.5, source="llm"),
            total=FieldConfidence(value=100.0, confidence=0.8, source="llm"),
        )
        validation = ValidationResult(passed=True, rules={"total_exists": True})

        engine = ConfidenceEngine()
        adjusted = engine.compute(receipt, validation)

        assert adjusted.merchant.confidence == 0.0
        assert adjusted.merchant.source == "null"
        # total stays unchanged
        assert adjusted.total.confidence == 0.8


# ======================================================================
# Test: Validator integration
# ======================================================================


class TestValidatorIntegration:
    """Test the receipt validator with realistic data."""

    def test_valid_receipt_passes(self):
        receipt = ReceiptData(
            total=FieldConfidence(value=110.0, confidence=0.9, source="llm"),
            subtotal=FieldConfidence(value=100.0, confidence=0.9, source="llm"),
            tax=FieldConfidence(value=10.0, confidence=0.9, source="llm"),
            currency=FieldConfidence(value="USD", confidence=1.0, source="llm"),
            date=FieldConfidence(value="2024-01-15", confidence=1.0, source="llm"),
            items=[
                LineItem(total_price=60.0),
                LineItem(total_price=40.0),
            ],
        )
        validator = ReceiptValidator(tolerance=0.02)
        result = validator.validate(receipt)

        assert result.passed is True
        assert result.warnings == []

    def test_invalid_receipt_fails(self):
        receipt = ReceiptData(
            total=FieldConfidence(value=200.0, confidence=0.9, source="llm"),
            subtotal=FieldConfidence(value=100.0, confidence=0.9, source="llm"),
            tax=FieldConfidence(value=10.0, confidence=0.9, source="llm"),
        )
        validator = ReceiptValidator()
        result = validator.validate(receipt)

        assert result.passed is False
        assert "subtotal_tax_sum" in result.rules
        assert result.rules["subtotal_tax_sum"] is False


# ======================================================================
# Test: Module-level extract() convenience function
# ======================================================================


class TestModuleLevelExtract:
    """Test the module-level extract() convenience function."""

    def test_extract_function_exists(self):
        assert callable(extract)

    def test_extract_with_image(self, config_with_mock: ReceiptConfig, mock_image: Image.Image):
        # extract() takes keyword-only config/provider args
        output = extract(mock_image, config=config_with_mock)
        assert isinstance(output, ReceiptOutput)


# ======================================================================
# Test: ReceiptOCR facade
# ======================================================================


class TestReceiptOCR:
    """Test the ReceiptOCR facade class."""

    def test_instantiate_default(self):
        ocr = ReceiptOCR()
        assert ocr._pipeline is not None

    def test_instantiate_with_config(self):
        config = ReceiptConfig(provider="mock_ocr")
        ocr = ReceiptOCR(config)
        assert ocr._pipeline.config.provider == "mock_ocr"

    def test_extract_method(self, mock_image: Image.Image):
        config = ReceiptConfig(provider="mock_ocr", llm_provider="mock")
        ocr = ReceiptOCR(config)
        output = ocr.extract(mock_image)

        assert isinstance(output, ReceiptOutput)

    def test_extract_with_provider_override(self, mock_image: Image.Image):
        config = ReceiptConfig(provider="mock_ocr", llm_provider="mock")
        ocr = ReceiptOCR(config)
        output = ocr.extract(mock_image, provider="mock_ocr")

        assert isinstance(output, ReceiptOutput)
        assert output.ocr.provider == "mock_ocr"


# ======================================================================
# Test: LLM Provider registry
# ======================================================================


class TestLLMRegistry:
    """Test that the LLM provider registry works correctly."""

    def test_mock_registered(self):
        klass = LLMProvider.get("mock")
        assert klass is MockLLMProvider

    def test_create_mock(self):
        provider = LLMProvider.create("mock")
        assert isinstance(provider, MockLLMProvider)
        assert provider.name == "mock"

    def test_unknown_raises(self):
        with pytest.raises(KeyError, match="Unknown LLM provider"):
            LLMProvider.get("nonexistent_provider")

    def test_registry_keys(self):
        assert "mock" in LLMProvider._registry


# ======================================================================
# Test: OCR Provider registry
# ======================================================================


class TestOCRRegistry:
    """Test that the OCR provider registry works correctly."""

    def test_mock_ocr_registered(self):
        klass = OCRProvider.get("mock_ocr")
        assert klass is MockOCRProvider

    def test_create_mock_ocr(self):
        provider = OCRProvider.create("mock_ocr")
        assert isinstance(provider, MockOCRProvider)

    def test_unknown_raises(self):
        with pytest.raises(KeyError, match="Unknown OCR provider"):
            OCRProvider.get("nonexistent_provider")


# ======================================================================
# Test: ReceiptOutput serialization round-trip
# ======================================================================


class TestOutputRoundTrip:
    """Verify ReceiptOutput survives JSON serialization."""

    def test_round_trip(self, config_with_mock: ReceiptConfig, mock_image: Image.Image):
        pipeline = ReceiptPipeline(config_with_mock)
        output = pipeline.process(mock_image)

        # Serialize to dict (simulates JSON)
        data = output.model_dump(mode="json")
        # Deserialize
        restored = ReceiptOutput.model_validate(data)

        assert restored.schema_version == output.schema_version
        assert restored.ocr.provider == output.ocr.provider
        assert len(restored.timings) == len(output.timings)
        assert restored.receipt.merchant == output.receipt.merchant


# ======================================================================
# Test: Full pipeline with conftest fixtures
# ======================================================================


class TestWithConftestFixtures:
    """Ensure conftest fixtures work properly."""

    def test_sample_ocr_blocks_fixture(self, sample_ocr_blocks):
        assert len(sample_ocr_blocks) == 15  # from conftest.py
        assert sample_ocr_blocks[0].text == "Carrefour"

    def test_mock_image_fixture(self, mock_image):
        assert mock_image.size == (400, 600)

    def test_sample_config_fixture(self, sample_config):
        assert sample_config.provider == "mock_ocr"
        assert sample_config.llm_provider == "mock"

    def test_minimal_ocr_blocks_fixture(self, minimal_ocr_blocks):
        assert len(minimal_ocr_blocks) == 2
