"""Tests for Phase 0 foundation: imports, models, config, helpers, CLI."""

from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

# ---------------------------------------------------------------------------
# Import smoke tests
# ---------------------------------------------------------------------------


class TestImports:
    """Every public module must be importable."""

    def test_import_receiptocr(self):
        import receiptocr

        assert receiptocr.__version__ == "1.0.0"

    def test_import_exceptions(self):
        from receiptocr.exceptions import (
            ConfigurationError,
            ExtractionError,
            OCRProviderError,
            PipelineInterruptedError,
            PreprocessingError,
            ReceiptOCRError,
            ValidationError,
        )

        # Inheritance chain
        assert issubclass(PreprocessingError, ReceiptOCRError)
        assert issubclass(OCRProviderError, ReceiptOCRError)
        assert issubclass(ExtractionError, ReceiptOCRError)
        assert issubclass(ValidationError, ReceiptOCRError)
        assert issubclass(ConfigurationError, ReceiptOCRError)
        assert issubclass(PipelineInterruptedError, ReceiptOCRError)

    def test_import_config(self):
        from receiptocr.config import PreprocessConfig, ReceiptConfig, ValidationConfig

        cfg = ReceiptConfig()
        assert cfg.provider == "paddle"
        assert cfg.preprocess.auto_rotate is True
        assert cfg.validation.tolerance == pytest.approx(0.02)

    def test_import_models(self):
        from receiptocr.models.output import OCRMetadata, ReceiptOutput, TimingInfo, ValidationResult
        from receiptocr.models.receipt import (
            FieldConfidence,
            LineItem,
            OCRTextBlock,
            ReceiptData,
            ReceiptStructure,
        )

    def test_import_providers(self):
        from receiptocr.providers import OCRProvider

        assert hasattr(OCRProvider, "recognize")

    def test_import_llm(self):
        from receiptocr.llm import LLMProvider, MockLLMProvider

        assert hasattr(LLMProvider, "extract")
        assert hasattr(MockLLMProvider, "name")

    def test_import_validators(self):
        from receiptocr.validators import DefaultValidator, Validator

        assert hasattr(Validator, "validate")

    def test_import_helpers(self):
        from receiptocr.utils.helpers import (
            clamp,
            compute_bbox_from_points,
            generate_processing_id,
            load_pdf_pages,
            merge_dicts_deep,
            normalize_image_path,
            parse_date_fuzzy,
            round_currency,
        )


# ---------------------------------------------------------------------------
# Config model tests
# ---------------------------------------------------------------------------


class TestConfig:
    def test_default_receipt_config(self):
        from receiptocr.config import ReceiptConfig

        cfg = ReceiptConfig()
        assert cfg.provider == "paddle"
        assert cfg.llm_provider is None
        assert cfg.llm_model is None
        assert cfg.confidence_threshold == pytest.approx(0.5)
        assert cfg.timeout == pytest.approx(60.0)

    def test_custom_receipt_config(self):
        from receiptocr.config import ReceiptConfig

        cfg = ReceiptConfig(provider="tesseract", timeout=30.0, confidence_threshold=0.8)
        assert cfg.provider == "tesseract"
        assert cfg.timeout == pytest.approx(30.0)
        assert cfg.confidence_threshold == pytest.approx(0.8)

    def test_preprocess_config_defaults(self):
        from receiptocr.config import PreprocessConfig

        pc = PreprocessConfig()
        assert pc.upscale_min_width == 1200
        assert pc.denoise is True

    def test_config_json_roundtrip(self):
        from receiptocr.config import ReceiptConfig

        cfg = ReceiptConfig(provider="easyocr")
        data = cfg.model_dump()
        restored = ReceiptConfig.model_validate(data)
        assert restored.provider == "easyocr"


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


class TestModels:
    def test_ocr_text_block(self):
        from receiptocr.models.receipt import OCRTextBlock

        block = OCRTextBlock(text="Milk", confidence=0.98, bbox=[0, 0, 10, 0, 10, 20, 0, 20])
        assert block.text == "Milk"
        assert block.confidence == pytest.approx(0.98)
        assert len(block.bbox) == 8

    def test_ocr_text_block_no_bbox(self):
        from receiptocr.models.receipt import OCRTextBlock

        block = OCRTextBlock(text="Hello", confidence=0.5)
        assert block.bbox is None

    def test_line_item(self):
        from receiptocr.models.receipt import LineItem

        item = LineItem(name="Milk", quantity=2, unit_price=3.5, total_price=7.0)
        assert item.name == "Milk"
        assert item.quantity == 2
        assert item.raw_text is None

    def test_field_confidence(self):
        from receiptocr.models.receipt import FieldConfidence

        fc = FieldConfidence(value="Carrefour", confidence=0.98, source="llm")
        assert fc.value == "Carrefour"
        assert fc.original_value is None

    def test_receipt_data_defaults(self):
        from receiptocr.models.receipt import ReceiptData

        rd = ReceiptData()
        assert rd.merchant is None
        assert rd.items == []

    def test_receipt_structure(self):
        from receiptocr.models.receipt import OCRTextBlock, ReceiptStructure

        rs = ReceiptStructure()
        assert rs.rows == []
        assert rs.merchant_section == []

    def test_validation_result(self):
        from receiptocr.models.output import ValidationResult

        vr = ValidationResult(passed=True, rules={"total_exists": True}, warnings=[])
        assert vr.passed is True

    def test_timing_info(self):
        from receiptocr.models.output import TimingInfo

        ti = TimingInfo(stage="ocr", duration_ms=420.0, success=True)
        assert ti.error is None

    def test_ocr_metadata(self):
        from receiptocr.models.output import OCRMetadata

        om = OCRMetadata(provider="paddle", normalized_count=15)
        assert om.provider_version is None

    def test_receipt_output_roundtrip(self):
        from receiptocr.models.output import ReceiptOutput, OCRMetadata, ValidationResult
        from receiptocr.models.receipt import ReceiptData

        out = ReceiptOutput(
            receipt=ReceiptData(),
            validation=ValidationResult(passed=False, rules={}),
            ocr=OCRMetadata(provider="tesseract"),
        )
        data = out.model_dump(mode="json")
        restored = ReceiptOutput.model_validate(data)
        assert restored.schema_version == "1.0.0"
        assert restored.ocr.provider == "tesseract"


# ---------------------------------------------------------------------------
# Helper tests
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_normalize_image_from_bytes(self):
        from receiptocr.utils.helpers import normalize_image_path

        img = Image.new("RGB", (100, 50), color="red")
        buf = BytesIO()
        img.save(buf, format="PNG")
        raw = buf.getvalue()

        result = normalize_image_path(raw)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"
        assert result.size == (100, 50)

    def test_normalize_image_from_pil(self):
        from receiptocr.utils.helpers import normalize_image_path

        img = Image.new("RGBA", (80, 60), color="blue")
        result = normalize_image_path(img)
        assert result.mode == "RGB"

    def test_normalize_image_from_path(self, tmp_path: Path):
        from receiptocr.utils.helpers import normalize_image_path

        img = Image.new("RGB", (50, 50))
        p = tmp_path / "test.png"
        img.save(p)

        result = normalize_image_path(str(p))
        assert result.size == (50, 50)

    def test_normalize_image_from_pathlib(self, tmp_path: Path):
        from receiptocr.utils.helpers import normalize_image_path

        img = Image.new("RGB", (30, 30))
        p = tmp_path / "test.jpg"
        img.save(p)

        result = normalize_image_path(p)
        assert result.size == (30, 30)

    def test_normalize_image_from_fileobj(self, tmp_path: Path):
        from receiptocr.utils.helpers import normalize_image_path

        img = Image.new("RGB", (40, 40))
        p = tmp_path / "test.bmp"
        img.save(p)

        with open(p, "rb") as f:
            result = normalize_image_path(f)
        assert result.size == (40, 40)

    def test_normalize_image_unsupported(self):
        from receiptocr.utils.helpers import normalize_image_path

        with pytest.raises(ValueError, match="Unsupported input type"):
            normalize_image_path(12345)  # type: ignore[arg-type]

    def test_compute_bbox_from_points(self):
        from receiptocr.utils.helpers import compute_bbox_from_points

        pts = [(0, 0), (100, 0), (100, 50), (0, 50)]
        bbox = compute_bbox_from_points(pts)
        assert bbox == [0.0, 00.0, 100.0, 0.0, 100.0, 50.0, 0.0, 50.0]

    def test_merge_dicts_deep(self):
        from receiptocr.utils.helpers import merge_dicts_deep

        d1 = {"a": 1, "b": {"c": 2, "d": 3}}
        d2 = {"b": {"c": 99, "e": 5}, "f": 6}
        result = merge_dicts_deep(d1, d2)
        assert result == {"a": 1, "b": {"c": 99, "d": 3, "e": 5}, "f": 6}
        # original not mutated
        assert d1["b"]["c"] == 2

    def test_generate_processing_id(self):
        from receiptocr.utils.helpers import generate_processing_id

        pid = generate_processing_id()
        assert isinstance(pid, str)
        assert len(pid) == 36  # UUID4 format
        # uniqueness
        pid2 = generate_processing_id()
        assert pid != pid2

    def test_parse_date_fuzzy(self):
        from receiptocr.utils.helpers import parse_date_fuzzy

        result = parse_date_fuzzy("2024-01-15")
        assert result is not None
        assert result.year == 2024
        assert result.month == 1
        assert result.day == 15

    def test_parse_date_fuzzy_invalid(self):
        from receiptocr.utils.helpers import parse_date_fuzzy

        assert parse_date_fuzzy("not-a-date") is None

    def test_clamp(self):
        from receiptocr.utils.helpers import clamp

        assert clamp(5, 0, 10) == 5
        assert clamp(-1, 0, 10) == 0
        assert clamp(15, 0, 10) == 10

    def test_round_currency(self):
        from receiptocr.utils.helpers import round_currency

        assert round_currency(3.456) == pytest.approx(3.46)
        assert round_currency(3.455) == pytest.approx(3.46)
        assert round_currency(3.445) == pytest.approx(3.44)  # banker's rounding


# ---------------------------------------------------------------------------
# Validator tests
# ---------------------------------------------------------------------------


class TestValidator:
    def test_valid_receipt(self):
        from receiptocr.models.receipt import FieldConfidence, LineItem, ReceiptData
        from receiptocr.validators import DefaultValidator

        rd = ReceiptData(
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
        result = DefaultValidator().validate(rd)
        assert result.passed is True
        assert result.warnings == []

    def test_missing_total(self):
        from receiptocr.models.receipt import ReceiptData
        from receiptocr.validators import DefaultValidator

        rd = ReceiptData()
        result = DefaultValidator().validate(rd)
        assert result.passed is False
        assert any("total" in w.lower() for w in result.warnings)

    def test_tax_mismatch(self):
        from receiptocr.models.receipt import FieldConfidence, ReceiptData
        from receiptocr.validators import DefaultValidator

        rd = ReceiptData(
            subtotal=FieldConfidence(value=100.0, confidence=0.9, source="ocr"),
            tax=FieldConfidence(value=10.0, confidence=0.9, source="ocr"),
            total=FieldConfidence(value=130.0, confidence=0.9, source="ocr"),  # wrong
            currency=FieldConfidence(value="TRY", confidence=1.0, source="ocr"),
        )
        result = DefaultValidator().validate(rd)
        assert result.passed is False

    def test_invalid_currency(self):
        from receiptocr.models.receipt import FieldConfidence, ReceiptData
        from receiptocr.validators import DefaultValidator

        rd = ReceiptData(
            total=FieldConfidence(value=50.0, confidence=0.9, source="ocr"),
            currency=FieldConfidence(value="TL", confidence=0.9, source="ocr"),
        )
        result = DefaultValidator().validate(rd)
        # currency_valid is False so overall should be False
        assert result.rules.get("currency_valid") is False


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


class TestCLI:
    def test_cli_version(self):
        from receiptocr.__main__ import _build_parser

        parser = _build_parser()
        # argparse version action raises SystemExit(0)
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--version"])
        assert exc_info.value.code == 0

    def test_cli_no_command(self):
        """No command should print help and exit 0."""
        from receiptocr.__main__ import cli

        with pytest.raises(SystemExit) as exc_info:
            sys.argv = ["receiptocr"]
            cli()
        assert exc_info.value.code == 0

    def test_extract_missing_file(self):
        from receiptocr.__main__ import cmd_extract

        args = MagicMock()
        args.source = "nonexistent.jpg"
        args.provider = "paddle"
        args.llm_provider = None
        args.output = None
        args.pretty = True
        assert cmd_extract(args) == 1

    def test_extract_graceful_degradation(self, tmp_path: Path):
        """Pipeline returns valid output even when OCR provider is unavailable."""
        from receiptocr.__main__ import cmd_extract

        img = Image.new("RGB", (100, 50))
        p = tmp_path / "receipt.jpg"
        img.save(p)

        args = MagicMock()
        args.source = str(p)
        args.provider = "paddle"
        args.llm_provider = None
        args.output = None
        args.pretty = True
        # Pipeline degrades gracefully — returns 0 with errors in output
        assert cmd_extract(args) == 0


# ---------------------------------------------------------------------------
# Exception tests
# ---------------------------------------------------------------------------


class TestExceptions:
    def test_base_exception_message(self):
        from receiptocr.exceptions import ReceiptOCRError

        exc = ReceiptOCRError("something broke")
        assert str(exc) == "something broke"

    def test_exception_with_cause(self):
        from receiptocr.exceptions import OCRProviderError

        original = ValueError("bad data")
        wrapped = OCRProviderError("OCR failed", cause=original)
        assert wrapped.cause is original
        assert wrapped.__cause__ is original
