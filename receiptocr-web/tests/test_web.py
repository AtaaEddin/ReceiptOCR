"""Tests for the ReceiptOCR Web UI."""

from __future__ import annotations

import io
from unittest.mock import MagicMock

import pytest

from receiptocr_web.components.config_builder import build_receipt_config
from receiptocr_web.components.result_renderer import render_output

# ======================================================================
# Config builder tests
# ======================================================================


class TestConfigBuilder:
    """Tests for build_receipt_config."""

    def test_default_config(self):
        config = build_receipt_config()
        assert config.provider == "mock"
        assert config.llm_provider is None
        assert config.llm_model is None
        assert config.preprocess.auto_rotate is True
        assert config.preprocess.deskew is True
        assert config.validation.tolerance == 0.02
        assert config.confidence_threshold == 0.5
        assert config.timeout == 60.0

    def test_custom_provider(self):
        config = build_receipt_config(provider="tesseract")
        assert config.provider == "tesseract"

    def test_custom_llm(self):
        config = build_receipt_config(llm_provider="openai", llm_model="gpt-4o")
        assert config.llm_provider == "openai"
        assert config.llm_model == "gpt-4o"

    def test_preprocessing_disabled(self):
        config = build_receipt_config(
            auto_rotate=False,
            deskew=False,
            denoise=False,
            enhance_contrast=False,
            crop_edges=False,
            perspective_correct=False,
        )
        assert config.preprocess.auto_rotate is False
        assert config.preprocess.deskew is False
        assert config.preprocess.denoise is False
        assert config.preprocess.enhance_contrast is False
        assert config.preprocess.crop_edges is False
        assert config.preprocess.perspective_correct is False

    def test_validation_tolerance(self):
        config = build_receipt_config(validation_tolerance=0.05)
        assert config.validation.tolerance == 0.05

    def test_upscale_min_width(self):
        config = build_receipt_config(upscale_min_width=800)
        assert config.preprocess.upscale_min_width == 800

    def test_timeout(self):
        config = build_receipt_config(timeout=30.0)
        assert config.timeout == 30.0



# ======================================================================
# Result renderer tests
# ======================================================================


class TestResultRenderer:
    """Tests for render_output."""

    def test_render_output_structure(self, sample_output):
        result = render_output(sample_output)
        assert "schema_version" in result
        assert "receipt" in result
        assert "validation" in result
        assert "ocr" in result
        assert "metadata" in result
        assert "timings" in result
        assert "errors" in result

    def test_render_schema_version(self, sample_output):
        result = render_output(sample_output)
        assert result["schema_version"] == "1.0.0"

    def test_render_receipt_fields(self, sample_output):
        result = render_output(sample_output)
        receipt = result["receipt"]
        assert receipt["merchant"]["value"] == "Carrefour"
        assert receipt["merchant"]["confidence"] == 0.95
        assert receipt["merchant"]["source"] == "llm"
        assert receipt["date"]["value"] == "2024-03-15"
        assert receipt["total"]["value"] == 100.89
        assert receipt["currency"]["value"] == "TRY"

    def test_render_items(self, sample_output):
        result = render_output(sample_output)
        items = result["receipt"]["line_items"]
        assert len(items) == 4
        assert items[0]["name"] == "Milk"
        assert items[0]["quantity"] == 2
        assert items[0]["unit_price"] == 12.50
        assert items[0]["total_price"] == 25.00

    def test_render_validation(self, sample_output):
        result = render_output(sample_output)
        assert result["validation"]["passed"] is True
        assert len(result["validation"]["rules"]) == 7
        assert result["validation"]["warnings"] == []

    def test_render_timings(self, sample_output):
        result = render_output(sample_output)
        assert len(result["timings"]) == 8
        assert result["timings"][0]["stage"] == "load_image"
        assert result["timings"][0]["duration_ms"] == 12.5
        assert result["timings"][0]["success"] is True

    def test_render_ocr_metadata(self, sample_output):
        result = render_output(sample_output)
        assert result["ocr"]["provider"] == "mock"
        assert result["ocr"]["normalized_count"] == 25

    def test_render_metadata(self, sample_output):
        result = render_output(sample_output)
        assert result["metadata"]["processing_id"] == "test-123"
        assert result["metadata"]["image_dimensions"]["width"] == 800

    def test_render_null_fields(self):
        """Receipt with no fields set should render all None."""
        from receiptocr.models.receipt import ReceiptData

        output = MagicMock()
        output.schema_version = "1.0.0"
        output.receipt = ReceiptData()
        output.validation = MagicMock(passed=False, rules={}, warnings=[])
        output.ocr = MagicMock(provider="mock", provider_version=None, normalized_count=0)
        output.metadata = {}
        output.timings = []
        output.errors = []

        result = render_output(output)
        assert result["receipt"]["merchant"] is None
        assert result["receipt"]["total"] is None
        assert result["receipt"]["line_items"] == []

    def test_render_empty_timings(self, sample_output):
        sample_output.timings = []
        result = render_output(sample_output)
        assert result["timings"] == []


# ======================================================================
# Health endpoint tests
# ======================================================================


class TestHealthEndpoint:
    """Tests for /health."""

    @pytest.mark.asyncio
    async def test_health_returns_ok(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"


# ======================================================================
# Home page tests
# ======================================================================


class TestHomePage:
    """Tests for GET /."""

    @pytest.mark.asyncio
    async def test_home_returns_200(self, client):
        resp = await client.get("/")
        assert resp.status_code == 200
        assert "ReceiptOCR" in resp.text

    @pytest.mark.asyncio
    async def test_home_has_upload_form(self, client):
        resp = await client.get("/")
        assert 'hx-post="/process"' in resp.text
        assert 'name="files"' in resp.text

    @pytest.mark.asyncio
    async def test_home_has_config_panel(self, client):
        resp = await client.get("/")
        assert 'name="provider"' in resp.text
        assert 'name="llm_provider"' in resp.text
        assert 'name="auto_rotate"' in resp.text

    @pytest.mark.asyncio
    async def test_home_has_alpine_js(self, client):
        resp = await client.get("/")
        assert "alpinejs" in resp.text

    @pytest.mark.asyncio
    async def test_home_has_htmx(self, client):
        resp = await client.get("/")
        assert "htmx.org" in resp.text

    @pytest.mark.asyncio
    async def test_home_has_tailwind(self, client):
        resp = await client.get("/")
        assert "tailwindcss.com" in resp.text


# ======================================================================
# Process endpoint tests
# ======================================================================


class TestProcessEndpoint:
    """Tests for POST /process."""

    @pytest.mark.asyncio
    async def test_process_no_files_returns_422(self, client):
        """Submitting with no files should return 422 validation error."""
        resp = await client.post("/process")
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_process_unsupported_extension(self, client):
        """A .gif file should be rejected."""
        files = [("files", ("test.gif", b"fake data", "image/gif"))]
        resp = await client.post("/process", files=files)
        assert resp.status_code == 200
        assert "Unsupported extension" in resp.text

    @pytest.mark.asyncio
    async def test_process_valid_image_with_mock(self, client):
        """A valid .jpg should be processed (mock provider will raise NotImplementedError)."""
        # Create a tiny valid JPEG
        from PIL import Image

        img = Image.new("RGB", (100, 100), color="white")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)

        files = [("files", ("receipt.jpg", buf.read(), "image/jpeg"))]
        resp = await client.post(
            "/process",
            files=files,
            data={"provider": "mock"},
        )
        assert resp.status_code == 200
        # Should either show results or a graceful error
        assert "Back to Upload" in resp.text

    @pytest.mark.asyncio
    async def test_process_exceeds_max_size(self, client):
        """Files exceeding max size should be rejected."""
        from receiptocr_web.config import config

        original = config.max_upload_size
        config.max_upload_size = 100  # 100 bytes limit
        try:
            big_data = b"x" * 200
            files = [("files", ("big.jpg", big_data, "image/jpeg"))]
            resp = await client.post("/process", files=files)
            assert resp.status_code == 200
            assert "exceeds maximum size" in resp.text
        finally:
            config.max_upload_size = original

    @pytest.mark.asyncio
    async def test_process_multiple_files(self, client):
        """Multiple files should all be processed."""
        from PIL import Image

        img = Image.new("RGB", (50, 50), color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        png_data = buf.read()

        files = [
            ("files", ("a.png", png_data, "image/png")),
            ("files", ("b.png", png_data, "image/png")),
        ]
        resp = await client.post("/process", files=files)
        assert resp.status_code == 200
        assert "Back to Upload" in resp.text

    @pytest.mark.asyncio
    async def test_process_with_config_params(self, client):
        """Config params should be forwarded to the pipeline."""
        from PIL import Image

        img = Image.new("RGB", (50, 50), color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)

        files = [("files", ("test.png", buf.read(), "image/png"))]
        resp = await client.post(
            "/process",
            files=files,
            data={
                "provider": "mock",
                "auto_rotate": "false",
                "deskew": "false",
                "upscale_min_width": "800",
                "validation_tolerance": "0.05",
                "confidence_threshold": "0.7",
                "timeout": "30",
            },
        )
        assert resp.status_code == 200


# ======================================================================
# Confidence color filter tests
# ======================================================================


class TestConfidenceColorFilter:
    """Tests for the confidence_color template filter."""

    def _get_filter(self):
        from receiptocr_web.main import confidence_color

        return confidence_color

    def test_high_confidence(self):
        fn = self._get_filter()
        result = fn(0.95)
        assert "green" in result

    def test_medium_confidence(self):
        fn = self._get_filter()
        result = fn(0.65)
        assert "yellow" in result

    def test_low_confidence(self):
        fn = self._get_filter()
        result = fn(0.3)
        assert "red" in result

    def test_none_confidence(self):
        fn = self._get_filter()
        result = fn(None)
        assert "gray" in result

    def test_boundary_0_8(self):
        fn = self._get_filter()
        result = fn(0.8)
        assert "green" in result

    def test_boundary_0_5(self):
        fn = self._get_filter()
        result = fn(0.5)
        assert "yellow" in result

    def test_boundary_0_49(self):
        fn = self._get_filter()
        result = fn(0.49)
        assert "red" in result
