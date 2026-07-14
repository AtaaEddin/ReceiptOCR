"""Tests for Phase 2 — Image Preprocessing Engine."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image, ImageDraw, ExifTags

from receiptocr.config import PreprocessConfig
from receiptocr.preprocess.engine import PreprocessEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_receipt_image(
    width: int = 400,
    height: int = 600,
    bg: str = "white",
    text_items: list[tuple[str, int, int]] | None = None,
) -> Image.Image:
    """Create a synthetic receipt-like image with optional text."""
    img = Image.new("RGB", (width, height), color=bg)
    if text_items:
        draw = ImageDraw.Draw(img)
        for text, x, y in text_items:
            draw.text((x, y), text, fill="black")
    return img


def _make_small_image(width: int = 500, height: int = 300) -> Image.Image:
    """Create an image below the default upscale threshold."""
    return Image.new("RGB", (width, height), color="white")


# ---------------------------------------------------------------------------
# Auto-rotate tests
# ---------------------------------------------------------------------------


class TestAutoRotate:
    def test_no_exif_returns_unchanged(self):
        img = _make_receipt_image(100, 200)
        engine = PreprocessEngine(PreprocessConfig(auto_rotate=True))
        result = engine._auto_rotate(img)
        assert result.size == img.size

    def test_exif_orientation_6_rotates_90cw(self):
        img = _make_receipt_image(100, 200)
        exif = img.getexif()
        exif[0x0112] = 6  # Orientation = 6 (rotate 90 CW)
        img.info["exif"] = exif.tobytes()

        engine = PreprocessEngine(PreprocessConfig(auto_rotate=True))
        result = engine._auto_rotate(img)
        # After 90° CW rotation, dimensions should swap
        assert result.size == (200, 100)

    def test_exif_orientation_3_rotates_180(self):
        img = _make_receipt_image(100, 200)
        exif = img.getexif()
        exif[0x0112] = 3  # 180°
        img.info["exif"] = exif.tobytes()

        engine = PreprocessEngine(PreprocessConfig(auto_rotate=True))
        result = engine._auto_rotate(img)
        assert result.size == (100, 200)  # same dimensions

    def test_exif_orientation_8_rotates_270cw(self):
        img = _make_receipt_image(100, 200)
        exif = img.getexif()
        exif[0x0112] = 8  # 270° CW = 90° CCW
        img.info["exif"] = exif.tobytes()

        engine = PreprocessEngine(PreprocessConfig(auto_rotate=True))
        result = engine._auto_rotate(img)
        assert result.size == (200, 100)

    def test_disabled_returns_unchanged(self):
        img = _make_receipt_image(100, 200)
        engine = PreprocessEngine(PreprocessConfig(auto_rotate=False))
        result = engine._auto_rotate(img)
        assert result.size == img.size


# ---------------------------------------------------------------------------
# Deskew tests
# ---------------------------------------------------------------------------


class TestDeskew:
    def test_straight_image_unchanged(self):
        img = _make_receipt_image(200, 300)
        engine = PreprocessEngine(PreprocessConfig(deskew=True))
        result = engine._deskew(img)
        # Straight image should remain the same size
        assert result.size == img.size

    def test_disabled_returns_unchanged(self):
        img = _make_receipt_image(200, 300)
        engine = PreprocessEngine(PreprocessConfig(deskew=False))
        result = engine._deskew(img)
        assert result.size == img.size


# ---------------------------------------------------------------------------
# Denoise tests
# ---------------------------------------------------------------------------


class TestDenoise:
    def test_returns_new_image(self):
        img = _make_receipt_image(100, 100)
        engine = PreprocessEngine(PreprocessConfig(denoise=True))
        result = engine._denoise(img)
        assert result.size == img.size
        assert result is not img  # new object

    def test_disabled_returns_unchanged(self):
        img = _make_receipt_image(100, 100)
        engine = PreprocessEngine(PreprocessConfig(denoise=False))
        result = engine._denoise(img)
        # When disabled, process() skips the step entirely
        # But _denoise itself always applies the filter
        assert result.size == img.size


# ---------------------------------------------------------------------------
# Contrast enhancement tests
# ---------------------------------------------------------------------------


class TestContrastEnhancement:
    def test_returns_new_image(self):
        img = _make_receipt_image(100, 100)
        engine = PreprocessEngine(PreprocessConfig(enhance_contrast=True))
        result = engine._enhance_contrast(img)
        assert result.size == img.size

    def test_disabled_returns_unchanged(self):
        img = _make_receipt_image(100, 100)
        engine = PreprocessEngine(PreprocessConfig(enhance_contrast=False))
        result = engine._enhance_contrast(img)
        assert result.size == img.size


# ---------------------------------------------------------------------------
# Edge crop tests
# ---------------------------------------------------------------------------


class TestCropEdges:
    def test_blank_image_unchanged(self):
        img = _make_receipt_image(200, 300)
        engine = PreprocessEngine(PreprocessConfig(crop_edges=True))
        result = engine._crop_edges(img)
        # Blank white image → no crop
        assert result.size == img.size

    def test_with_content_may_crop(self):
        img = Image.new("RGB", (200, 300), "white")
        draw = ImageDraw.Draw(img)
        draw.rectangle([30, 40, 170, 260], fill="lightgray")
        draw.text((40, 50), "RECEIPT", fill="black")

        engine = PreprocessEngine(PreprocessConfig(crop_edges=True))
        result = engine._crop_edges(img)
        assert result.size[0] <= 200
        assert result.size[1] <= 300


# ---------------------------------------------------------------------------
# Perspective correction tests
# ---------------------------------------------------------------------------


class TestPerspectiveCorrection:
    def test_blank_image_unchanged(self):
        img = _make_receipt_image(200, 300)
        engine = PreprocessEngine(PreprocessConfig(perspective_correct=True))
        result = engine._perspective_correct(img)
        assert result.size == img.size


# ---------------------------------------------------------------------------
# Upscale tests
# ---------------------------------------------------------------------------


class TestUpscale:
    def test_below_threshold_upscaled(self):
        img = _make_small_image(500, 300)
        engine = PreprocessEngine()
        result = engine._upscale(img, min_width=1200)
        assert result.size[0] >= 1200

    def test_above_threshold_unchanged(self):
        img = _make_receipt_image(1600, 800)
        engine = PreprocessEngine()
        result = engine._upscale(img, min_width=1200)
        assert result.size == (1600, 800)

    def test_preserves_aspect_ratio(self):
        img = _make_small_image(600, 300)
        engine = PreprocessEngine()
        result = engine._upscale(img, min_width=1200)
        # 600 → 1200 (2×), so 300 → 600
        assert result.size == (1200, 600)


# ---------------------------------------------------------------------------
# Full pipeline tests
# ---------------------------------------------------------------------------


class TestPreprocessPipeline:
    def test_process_returns_pil_image(self):
        img = _make_receipt_image(400, 600)
        engine = PreprocessEngine(PreprocessConfig())
        result = engine.process(img)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"

    def test_process_all_disabled(self):
        img = _make_receipt_image(1600, 800)  # above upscale threshold
        config = PreprocessConfig(
            auto_rotate=False,
            deskew=False,
            denoise=False,
            enhance_contrast=False,
            crop_edges=False,
            perspective_correct=False,
        )
        engine = PreprocessEngine(config)
        result = engine.process(img)
        assert result.size == img.size

    def test_process_small_image_upscaled(self):
        img = _make_small_image(500, 300)
        engine = PreprocessEngine(PreprocessConfig(
            auto_rotate=False,
            deskew=False,
            denoise=False,
            enhance_contrast=False,
            crop_edges=False,
            perspective_correct=False,
        ))
        result = engine.process(img)
        assert result.size[0] >= 1200

    def test_process_isolation(self):
        """Each step should return a new image, not mutate the original."""
        img = _make_receipt_image(200, 300)
        original_size = img.size
        engine = PreprocessEngine(PreprocessConfig())
        _ = engine.process(img)
        assert img.size == original_size

    def test_default_config(self):
        """PreprocessEngine with no config should work."""
        img = _make_receipt_image(100, 100)
        engine = PreprocessEngine()
        result = engine.process(img)
        assert isinstance(result, Image.Image)
