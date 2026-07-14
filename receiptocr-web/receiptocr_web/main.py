"""FastAPI application for ReceiptOCR Web UI."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from receiptocr import ReceiptOCR

from receiptocr_web.components.config_builder import build_receipt_config
from receiptocr_web.components.result_renderer import render_output
from receiptocr_web.config import config

# ---------------------------------------------------------------------------
# Static files
# ---------------------------------------------------------------------------

static_dir = Path(__file__).parent / "static"
static_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="ReceiptOCR Web",
    description="Browser-based interface for ReceiptOCR",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

# ---------------------------------------------------------------------------
# Template filters
# ---------------------------------------------------------------------------


def confidence_color(confidence: float | None) -> str:
    """Return a Tailwind CSS class based on the confidence level."""
    if confidence is None:
        return "bg-gray-100 text-gray-600 dark:bg-gray-700 dark:text-gray-300"
    if confidence >= 0.8:
        return "bg-green-100 text-green-800 dark:bg-green-900 dark:text-green-200"
    if confidence >= 0.5:
        return "bg-yellow-100 text-yellow-800 dark:bg-yellow-900 dark:text-yellow-200"
    return "bg-red-100 text-red-800 dark:bg-red-900 dark:text-red-200"


# Register the filter on the Jinja2 environment so templates can use it
templates.env.filters["confidence_color"] = confidence_color


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page with upload form and config panel."""
    return templates.TemplateResponse(request, "index.html")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/process", response_class=HTMLResponse)
async def process_receipt(
    request: Request,
    files: list[UploadFile] = File(...),
    provider: str = Form("mock"),
    llm_provider: str | None = Form(None),
    llm_model: str | None = Form(None),
    auto_rotate: bool = Form(True),
    deskew: bool = Form(True),
    denoise: bool = Form(True),
    enhance_contrast: bool = Form(True),
    crop_edges: bool = Form(True),
    perspective_correct: bool = Form(True),
    upscale_min_width: int = Form(1200),
    validation_tolerance: float = Form(0.02),
    confidence_threshold: float = Form(0.5),
    timeout: float = Form(60.0),
):
    """Handle file upload, run extraction, and return rendered results."""
    receipt_config = build_receipt_config(
        provider=provider,
        llm_provider=llm_provider if llm_provider else None,
        llm_model=llm_model if llm_model else None,
        auto_rotate=auto_rotate,
        deskew=deskew,
        denoise=denoise,
        enhance_contrast=enhance_contrast,
        crop_edges=crop_edges,
        perspective_correct=perspective_correct,
        upscale_min_width=upscale_min_width,
        validation_tolerance=validation_tolerance,
        confidence_threshold=confidence_threshold,
        timeout=timeout,
    )

    results: list[dict] = []

    for file in files:
        filename = file.filename or "unknown"
        ext = Path(filename).suffix.lower()

        # Validate extension
        if ext not in config.allowed_extensions:
            results.append({"filename": filename, "error": f"Unsupported extension: {ext}"})
            continue

        # Read content and validate size
        content = await file.read()
        if len(content) > config.max_upload_size:
            results.append({"filename": filename, "error": "File exceeds maximum size"})
            continue

        # Save to temp file
        tmp_path = config.upload_dir / f"{uuid4()}{ext}"
        tmp_path.write_bytes(content)

        try:
            ocr = ReceiptOCR(receipt_config)
            output = ocr.extract(tmp_path)
            results.append(
                {
                    "filename": filename,
                    "output": render_output(output),
                }
            )
        except NotImplementedError as exc:
            # ReceiptOCR.extract() not yet implemented — graceful fallback
            results.append({"filename": filename, "error": f"Extraction not available: {exc}"})
        except Exception as exc:
            results.append({"filename": filename, "error": str(exc)})
        finally:
            tmp_path.unlink(missing_ok=True)

    return templates.TemplateResponse(
        request,
        "result.html",
        {"results": results},
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run():
    """Entry point for the ``receiptocr-web`` CLI command."""
    import uvicorn

    uvicorn.run(
        "receiptocr_web.main:app",
        host=config.host,
        port=config.port,
        reload=True,
    )
