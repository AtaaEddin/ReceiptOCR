# Agents.md — ReceiptOCR Web

> **ReceiptOCR Web** is a browser-based UI for the ReceiptOCR Python package. Upload receipt images, configure extraction options, and view structured results with visual cards, validation status, and raw JSON.

---

## Project Overview

| Item | Detail |
|------|--------|
| **Package name** | `receiptocr-web` |
| **Version** | 1.0.0 |
| **Python** | ≥ 3.10 |
| **Build** | Hatchling (`pyproject.toml`) |
| **Tests** | pytest, 37 tests passing |
| **Lint** | ruff (all checks passed) |
| **Dependencies** | `fastapi`, `uvicorn`, `jinja2`, `python-multipart`, `receiptocr` |
| **CDN deps** | Tailwind CSS, HTMX, Alpine.js, Prism.js |

---

## Directory Layout

```
receiptocr-web/
├── pyproject.toml              # Project metadata, dependencies, entry point
├── README.md                   # Setup, usage, architecture docs
├── .env.example                # Environment variables template
├── .gitignore                  # uploads/, __pycache__, .env
│
├── receiptocr_web/
│   ├── __init__.py             # Package marker, __version__
│   ├── main.py                 # FastAPI app, routes (/ , /process, /health)
│   ├── config.py               # WebConfig (host, port, upload_dir, max_size, extensions)
│   │
│   ├── components/
│   │   ├── __init__.py
│   │   ├── config_builder.py   # Form data → ReceiptConfig
│   │   └── result_renderer.py  # ReceiptOutput → template-safe dict
│   │
│   ├── templates/
│   │   ├── base.html           # Layout: nav, theme toggle, CDN imports
│   │   ├── index.html          # Upload form, drag-drop zone, settings panel
│   │   ├── result.html         # Tabbed results (Overview/Items/Validation/Timings/Raw JSON)
│   │   └── partials/           # (not used — all partials inline in result.html)
│   │
│   ├── static/
│   │   └── css/
│   │       └── custom.css      # Scrollbar, drag-over, HTMX indicator styles
│   │
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py         # Fixtures: sample ReceiptOutput, test client
│       └── test_web.py         # 37 tests (config, renderer, routes, filter)
│
└── uploads/                    # Temp upload directory (gitignored, created on startup)
```

---

## Architecture

```
Browser                          FastAPI Server                    ReceiptOCR Package
┌──────────┐                     ┌──────────────┐                    ┌──────────────────┐
│  Upload  │  POST /process     │  process_receipt│  ReceiptConfig   │  ReceiptPipeline   │
│  image   │ ───────────────►   │  (builds cfg)  │ ──────────────►   │  .process(image)   │
│  + opts  │ ◄───────────────   │  (calls OCR)   │                   │  (9 stages)        │
│          │  result.html       │  (renders)     │                   └──────────────────┘
│  Results │                     └──────────────┘
└──────────┘                         │
   ▲                                  ▼
   │                          ┌──────────────┐
   └───────────────────────── │  Jinja2      │
                              │  Templates   │
                              │  + HTMX/     │
                              │  Alpine.js   │
                              └──────────────┘
```

### Tech stack rationale

- **FastAPI** — async, auto-generated OpenAPI docs, built-in file upload handling
- **Jinja2** — server-rendered templates, no build step, easy to modify
- **HTMX** — AJAX file upload without page reload, loading indicators, no JS framework overhead
- **Alpine.js** — interactive UI (collapsible settings, tab switching, theme toggle, file previews)
- **Tailwind CSS (CDN)** — responsive design, dark mode, no CSS build step
- **Single Python project** — no Node.js, no bundler, no separate frontend repo

---

## Routes

| Method | Path | Handler | Description |
|--------|------|---------|-------------|
| `GET` | `/` | `home()` | Upload form with config panel |
| `POST` | `/process` | `process_receipt()` | Handle uploads, run pipeline, render results |
| `GET` | `/health` | `health()` | Health check: `{"status": "ok"}` |
| `GET` | `/static/...` | `StaticFiles` | Serve CSS and other static assets |

---

## Form Parameters (POST /process)

All parameters from `index.html` map directly to `ReceiptConfig`:

| Form Field | Type | Default | Maps To |
|------------|------|---------|---------|
| `files` | `list[UploadFile]` | required | Uploaded images |
| `provider` | `str` | `"mock"` | `ReceiptConfig.provider` |
| `llm_provider` | `str \| None` | `""` → `None` | `ReceiptConfig.llm_provider` |
| `llm_model` | `str \| None` | `""` → `None` | `ReceiptConfig.llm_model` |
| `auto_rotate` | `bool` | `True` | `PreprocessConfig.auto_rotate` |
| `deskew` | `bool` | `True` | `PreprocessConfig.deskew` |
| `denoise` | `bool` | `True` | `PreprocessConfig.denoise` |
| `enhance_contrast` | `bool` | `True` | `PreprocessConfig.enhance_contrast` |
| `crop_edges` | `bool` | `True` | `PreprocessConfig.crop_edges` |
| `perspective_correct` | `bool` | `True` | `PreprocessConfig.perspective_correct` |
| `upscale_min_width` | `int` | `1200` | `PreprocessConfig.upscale_min_width` |
| `validation_tolerance` | `float` | `0.02` | `ValidationConfig.tolerance` |
| `confidence_threshold` | `float` | `0.5` | `ReceiptConfig.confidence_threshold` |
| `timeout` | `float` | `60.0` | `ReceiptConfig.timeout` |

**Note:** Preprocessing checkboxes use the hidden-field pattern (`<input type="hidden" name="X" value="false">` + `<input type="checkbox" name="X" value="true" checked>`) so unchecked boxes correctly submit `false`.

---

## Components

### `config_builder.py` — `build_receipt_config(**kwargs) -> ReceiptConfig`

Converts web form parameters into a `ReceiptConfig`. Every parameter has a default matching the HTML form defaults. This is the single source of truth for config mapping.

### `result_renderer.py` — `render_output(output: ReceiptOutput) -> dict`

Flattens `ReceiptOutput` into a template-safe dict structure. Key transformations:
- `ReceiptData` fields → `{value, confidence, source, original_value}` dicts (or `None`)
- `items` → `line_items` (renamed to avoid Jinja2 `dict.items()` collision)
- `timings` → list of `{stage, duration_ms, success, error}` dicts
- `ocr.raw_output` is intentionally omitted (too large for template rendering)

---

## Template Structure

### `base.html`
- `<html>` with Alpine.js dark mode (`x-data="{ dark: localStorage.getItem('theme') === 'dark' }"`)
- Tailwind CSS via CDN with `darkMode: 'class'` config
- HTMX + Alpine.js + Prism.js CDNs
- Nav bar with logo, title, theme toggle
- `{% block title %}` and `{% block content %}` and `{% block head %}` slots

### `index.html` (upload page)
- Hero heading
- HTMX form (`hx-post="/process" hx-encoding="multipart/form-data"`)
- Drag-and-drop upload zone with Alpine.js file management
- Preview thumbnails with remove buttons
- Collapsible settings panel (Alpine.js `x-data="{ open: false }"`)
- Submit button with loading spinner (HTMX indicator)
- `#results-area` div for HTMX response injection

### `result.html` (results page)
- Back-to-upload link
- Error banners for failed files
- Per-file result blocks with Alpine.js tab switching:
  - **Overview** — grid of receipt field cards with confidence badges
  - **Items** — table of line items (name, qty, unit price, total)
  - **Validation** — pass/fail badge, per-rule breakdown, warnings
  - **Timings** — CSS bar chart of stage durations
  - **Raw JSON** — copyable pre-formatted output with `tojson` filter
- Template filter `| confidence_color` → green/yellow/red badges

---

## Running

```bash
# Install dependencies
pip install -e ".[dev]"

# Ensure ReceiptOCR package is available (editable from sibling)
pip install -e ../ReceiptOCR

# Start dev server
uvicorn receiptocr_web.main:app --reload
# or
receiptocr-web

# Run tests
pytest receiptocr_web/tests/ -v

# Lint
ruff check receiptocr_web/ tests/
```

---

## Adding a New Page

1. Add a route in `main.py` (decorated with `@app.get("/path")`)
2. Create a template in `receiptocr_web/templates/` extending `base.html`
3. Use `{% extends "base.html" %}` and `{% block content %}`
4. If the page needs static assets, add them to `receiptocr_web/static/`

---

## Adding a New Configuration Option

1. Add the form field in `templates/index.html` inside the settings panel
2. Add the `Form(...)` parameter to `process_receipt()` in `main.py`
3. Pass it through to `build_receipt_config()` call
4. Add it to `config_builder.py` function signature and forward to `ReceiptConfig`
5. Add it to `PreprocessConfig`, `ValidationConfig`, or `ReceiptConfig` as appropriate

---

## Key Files for Common Tasks

| Task | Files to modify |
|------|-----------------|
| Change upload handling | `main.py` (process_receipt route) |
| Add config option | `main.py` + `config_builder.py` + `index.html` |
| Change result display | `result.html` |
| Add new tab/page | `result.html` (tab) or new template + route |
| Style changes | `base.html` (Tailwind classes), `static/css/custom.css` |
| Theme customization | `base.html` (Tailwind config script) |
| File validation | `main.py` (extension/size checks) + `config.py` (allowed_extensions) |

---

## Known Limitations

- **ReceiptOCR.extract() not fully wired** — The core `ReceiptOCR.extract()` currently raises `NotImplementedError`. The web UI gracefully catches this and displays the error message. Once the core pipeline is implemented, the web UI will work end-to-end.
- **Single-threaded processing** — Each file is processed synchronously. For large batches, consider async workers.
- **No authentication** — The web UI has no auth layer. Deploy behind a reverse proxy with auth if exposing publicly.
- **CDN dependencies** — Tailwind/HTMX/Alpine load from CDN. Requires internet connection. For offline use, bundle locally.
- **Upload directory cleanup** — Temp files are deleted after processing, but the `uploads/` directory itself persists. Consider periodic cleanup.
