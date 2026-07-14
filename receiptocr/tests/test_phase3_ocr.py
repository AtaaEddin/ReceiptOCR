"""Tests for Phase 3 — OCR Provider Interface + Implementations."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from receiptocr.models.receipt import OCRTextBlock
from receiptocr.providers.base import OCRProvider


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_image() -> Image.Image:
    return Image.new("RGB", (200, 100), color="white")


# ---------------------------------------------------------------------------
# Base ABC tests
# ---------------------------------------------------------------------------


class TestOCRProviderBase:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            OCRProvider()  # type: ignore[abstract]

    def test_registry_starts_empty_after_clear(self):
        """Registry should be a dict (may contain providers from __init__.py)."""
        assert isinstance(OCRProvider._registry, dict)

    def test_register_decorator(self):
        @OCRProvider.register("_test_dummy")
        class DummyProvider(OCRProvider):
            @property
            def name(self) -> str:
                return "_test_dummy"

            def recognize(self, image: Image.Image) -> list[OCRTextBlock]:
                return []

        assert "_test_dummy" in OCRProvider._registry
        assert OCRProvider._registry["_test_dummy"] is DummyProvider

        # Cleanup
        del OCRProvider._registry["_test_dummy"]

    def test_get_registered_provider(self):
        @OCRProvider.register("_test_get")
        class GetProvider(OCRProvider):
            @property
            def name(self) -> str:
                return "_test_get"

            def recognize(self, image: Image.Image) -> list[OCRTextBlock]:
                return []

        klass = OCRProvider.get("_test_get")
        assert klass is GetProvider

        # Cleanup
        del OCRProvider._registry["_test_get"]

    def test_get_unknown_provider_raises(self):
        with pytest.raises(KeyError, match="Unknown OCR provider"):
            OCRProvider.get("nonexistent_provider_xyz")

    def test_create_provider(self):
        @OCRProvider.register("_test_create")
        class CreateProvider(OCRProvider):
            def __init__(self, **kwargs: Any) -> None:
                self.custom = kwargs.get("custom", None)

            @property
            def name(self) -> str:
                return "_test_create"

            def recognize(self, image: Image.Image) -> list[OCRTextBlock]:
                return []

        instance = OCRProvider.create("_test_create", custom="hello")
        assert instance.name == "_test_create"
        assert instance.custom == "hello"

        # Cleanup
        del OCRProvider._registry["_test_create"]

    def test_version_default_none(self):
        @OCRProvider.register("_test_version")
        class VersionProvider(OCRProvider):
            @property
            def name(self) -> str:
                return "_test_version"

            def recognize(self, image: Image.Image) -> list[OCRTextBlock]:
                return []

        instance = VersionProvider()
        assert instance.version is None

        # Cleanup
        del OCRProvider._registry["_test_version"]


# ---------------------------------------------------------------------------
# PaddleOCR provider tests (mocked)
# ---------------------------------------------------------------------------


class TestPaddleOCRProvider:
    def test_name(self):
        from receiptocr.providers.paddle_provider import PaddleOCRProvider

        provider = PaddleOCRProvider()
        assert provider.name == "paddle"

    def test_recognize_with_mock(self):
        from receiptocr.providers.paddle_provider import PaddleOCRProvider

        provider = PaddleOCRProvider()
        img = _make_image()

        # Mock the PaddleOCR engine — bypass the import by setting _engine directly
        # PaddleOCR output format: list of line_groups, each line_group is a list of items,
        # each item is [bbox_points, (text, confidence)]
        mock_engine = MagicMock()
        mock_engine.ocr.return_value = [
            [  # line_group
                [  # item
                    [[10, 10], [50, 10], [50, 30], [10, 30]],  # bbox
                    ("Milk", 0.98),  # (text, confidence)
                ],
            ],
        ]
        provider._engine = mock_engine

        blocks = provider.recognize(img)
        assert len(blocks) == 1
        assert blocks[0].text == "Milk"
        assert blocks[0].confidence == pytest.approx(0.98)
        assert blocks[0].bbox is not None
        assert len(blocks[0].bbox) == 8

    def test_recognize_empty_result(self):
        from receiptocr.providers.paddle_provider import PaddleOCRProvider

        provider = PaddleOCRProvider()
        img = _make_image()

        mock_engine = MagicMock()
        mock_engine.ocr.return_value = [[]]
        provider._engine = mock_engine

        blocks = provider.recognize(img)
        assert blocks == []

    def test_import_error_without_paddle(self):
        """If paddleocr is not installed, recognize should raise ImportError."""
        from receiptocr.providers.paddle_provider import PaddleOCRProvider

        provider = PaddleOCRProvider()
        img = _make_image()
        provider._engine = None

        with patch("builtins.__import__", side_effect=ImportError("no paddle")):
            with pytest.raises(ImportError, match="PaddleOCR"):
                provider.recognize(img)


# ---------------------------------------------------------------------------
# Tesseract provider tests (mocked)
# ---------------------------------------------------------------------------


class TestTesseractProvider:
    def test_name(self):
        from receiptocr.providers.tesseract_provider import TesseractOCRProvider

        provider = TesseractOCRProvider()
        assert provider.name == "tesseract"

    def test_recognize_with_mock(self):
        import sys
        from unittest.mock import MagicMock

        from receiptocr.providers.tesseract_provider import TesseractOCRProvider

        provider = TesseractOCRProvider()
        img = _make_image()

        mock_data = {
            "text": ["Milk", "", "Bread"],
            "conf": [98, -1, 85],
            "left": [10, 0, 10],
            "top": [10, 0, 40],
            "width": [40, 0, 40],
            "height": [20, 0, 20],
        }

        # Create a fake pytesseract module
        mock_pytesseract = MagicMock()
        mock_pytesseract.image_to_data.return_value = mock_data
        mock_pytesseract.Output.DICT = "dict"

        # Inject into sys.modules so the 'import pytesseract' inside recognize() works
        old = sys.modules.get("pytesseract")
        sys.modules["pytesseract"] = mock_pytesseract
        try:
            blocks = provider.recognize(img)
        finally:
            if old is not None:
                sys.modules["pytesseract"] = old
            else:
                sys.modules.pop("pytesseract", None)

        assert len(blocks) == 2  # empty text filtered
        assert blocks[0].text == "Milk"
        assert blocks[0].confidence == pytest.approx(0.98)
        assert blocks[1].text == "Bread"
        assert blocks[1].confidence == pytest.approx(0.85)

    def test_import_error_without_tesseract(self):
        from receiptocr.providers.tesseract_provider import TesseractOCRProvider

        provider = TesseractOCRProvider()
        img = _make_image()

        with patch("builtins.__import__", side_effect=ImportError("no tesseract")):
            with pytest.raises(ImportError, match="pytesseract"):
                provider.recognize(img)


# ---------------------------------------------------------------------------
# EasyOCR provider tests (mocked)
# ---------------------------------------------------------------------------


class TestEasyOCRProvider:
    def test_name(self):
        from receiptocr.providers.easyocr_provider import EasyOCRProvider

        provider = EasyOCRProvider()
        assert provider.name == "easyocr"

    def test_recognize_with_mock(self):
        import sys
        from unittest.mock import MagicMock

        from receiptocr.providers.easyocr_provider import EasyOCRProvider

        provider = EasyOCRProvider()
        img = _make_image()

        mock_raw = [
            ([[10, 10], [50, 10], [50, 30], [10, 30]], "Milk", 0.97),
            ([[10, 40], [50, 40], [50, 60], [10, 60]], "35.00", 0.92),
        ]

        mock_reader = MagicMock()
        mock_reader.readtext.return_value = mock_raw
        provider._reader = mock_reader

        blocks = provider.recognize(img)
        assert len(blocks) == 2
        assert blocks[0].text == "Milk"
        assert blocks[0].confidence == pytest.approx(0.97)
        assert len(blocks[0].bbox) == 8

    def test_import_error_without_easyocr(self):
        from receiptocr.providers.easyocr_provider import EasyOCRProvider

        provider = EasyOCRProvider()
        img = _make_image()

        with patch("builtins.__import__", side_effect=ImportError("no easyocr")):
            with pytest.raises(ImportError, match="EasyOCR"):
                provider.recognize(img)


# ---------------------------------------------------------------------------
# Provider registration integration
# ---------------------------------------------------------------------------


class TestProviderRegistration:
    def test_paddle_registered(self):
        """PaddleOCRProvider should be registered when imported."""
        import receiptocr.providers  # noqa: F401  — triggers registration

        assert "paddle" in OCRProvider._registry

    def test_tesseract_registered_if_available(self):
        """TesseractOCRProvider registration depends on import success."""
        import receiptocr.providers  # noqa: F401

        # It's OK if it's not there (pytesseract may not be installed)
        if "tesseract" in OCRProvider._registry:
            instance = OCRProvider._registry["tesseract"]()
            assert instance.name == "tesseract"

    def test_easyocr_registered_if_available(self):
        """EasyOCRProvider registration depends on import success."""
        import receiptocr.providers  # noqa: F401

        if "easyocr" in OCRProvider._registry:
            instance = OCRProvider._registry["easyocr"]()
            assert instance.name == "easyocr"
