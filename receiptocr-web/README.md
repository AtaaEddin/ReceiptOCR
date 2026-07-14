# ReceiptOCR Web

Browser-based interface for [ReceiptOCR](https://github.com/ReceiptOCR/ReceiptOCR) — upload receipt images and view structured extraction results.

## Quick Start

```bash
# Install dependencies
pip install -e ".[dev]"

# Copy environment config
cp .env.example .env

# Run the server
receiptocr-web

# Or directly with uvicorn
uvicorn receiptocr_web.main:app --reload
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## Features

- **Drag & Drop Upload** — drop one or more receipt images
- **File Preview** — see thumbnails before processing
- **Configurable Pipeline** — toggle preprocessing steps, choose OCR/LLM providers
- **Rich Results** — tabbed view with Overview, Items, Validation, Timings, and Raw JSON
- **Dark Mode** — automatic theme toggle with local storage persistence
- **Responsive** — works on desktop and mobile

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `RECEIPTOCR_WEB_HOST` | `0.0.0.0` | Bind address |
| `RECEIPTOCR_WEB_PORT` | `8000` | Bind port |
| `RECEIPTOCR_WEB_MAX_UPLOAD_SIZE` | `20971520` (20 MB) | Max upload size in bytes |
| `OPENAI_API_KEY` | — | OpenAI API key (if using OpenAI LLM) |
| `ANTHROPIC_API_KEY` | — | Anthropic API key (if using Anthropic LLM) |

### Configuration Panel

The web UI provides a collapsible configuration panel with:

- **OCR Provider** — `mock`, `paddle`, `tesseract`, `easyocr`
- **LLM Provider** — `none`, `mock`, `openai`, `anthropic`
- **LLM Model** — free-text model name
- **Preprocessing** — toggle auto-rotate, deskew, denoise, contrast, crop, perspective
- **Parameters** — min width, validation tolerance, confidence threshold, timeout

## Tech Stack

- **Backend:** FastAPI + Python 3.10+
- **Templates:** Jinja2
- **Interactivity:** HTMX (form submission) + Alpine.js (UI state)
- **Styling:** Tailwind CSS (CDN)
- **OCR Engine:** ReceiptOCR package

## Project Structure

```
receiptocr-web/
├── pyproject.toml
├── .env.example
├── README.md
├── receiptocr_web/
│   ├── __init__.py
│   ├── main.py              # FastAPI app + routes
│   ├── config.py             # Web server config
│   ├── components/
│   │   ├── config_builder.py # Form → ReceiptConfig
│   │   └── result_renderer.py # ReceiptOutput → template dict
│   ├── templates/
│   │   ├── base.html         # Layout with nav, dark mode
│   │   ├── index.html        # Upload form + settings
│   │   └── result.html       # Tabbed results view
│   └── static/
│       └── css/custom.css    # Scrollbar, transitions
├── tests/
│   ├── conftest.py
│   └── test_web.py
└── uploads/                  # Temp upload directory (gitignored)
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Home page with upload form |
| `POST` | `/process` | Process uploaded files |
| `GET` | `/health` | Health check (`{"status": "ok"}`) |
