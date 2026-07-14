# Agents.md — ReceiptOCR

> **ReceiptOCR** turns any receipt image into validated, structured JSON using a 9-stage pipeline: preprocessing → OCR → normalization → reconstruction → LLM extraction → validation → confidence scoring → output.

---

## Project Overview

| Item | Detail |
|------|--------|
| **Package name** | `receiptocr` |
| **Version** | 1.0.0 |
| **Python** | ≥ 3.10 |
| **Build** | Hatchling (`pyproject.toml`) |
| **Tests** | pytest, 204 tests passing |
| **Lint** | ruff (E,F,I,N,W,UP), mypy strict |
| **Dependencies** | Core: `pillow`, `numpy`. Optional: `paddleocr`, `pytesseract`, `easyocr`, `openai`, `anthropic`, `pymupdf` |

---

## Directory Layout

```
receiptocr/
├── __init__.py              # Public API: ReceiptOCR, extract(), model re-exports
├── __main__.py              # CLI: receiptocr extract / validate
├── config.py                # ReceiptConfig, PreprocessConfig, ValidationConfig (pydantic)
├── exceptions.py            # ReceiptOCRError hierarchy (7 subclasses)
│
├── models/                  # Canonical data shapes
│   ├── __init__.py
│   ├── receipt.py           # OCRTextBlock, LineItem, FieldConfidence, ReceiptData, ReceiptStructure
│   └── output.py            # ReceiptOutput, ValidationResult, TimingInfo, OCRMetadata
│
├── pipeline/                # Orchestrator
│   ├── __init__.py
│   └── engine.py            # ReceiptPipeline.process() — 9-stage flow
│
├── preprocess/              # Image transformation
│   ├── __init__.py
│   └── engine.py            # PreprocessEngine (auto-rotate, deskew, denoise, contrast, crop, perspective, upscale)
│
├── providers/               # OCR backends (pluggable)
│   ├── __init__.py          # Auto-registers all providers on import
│   ├── base.py              # OCRProvider ABC + registry (register/get/create)
│   ├── paddle_provider.py   # PaddleOCR adapter
│   ├── tesseract_provider.py # pytesseract adapter
│   └── easyocr_provider.py  # EasyOCR adapter
│
├── normalization/           # Standardize OCR output
│   ├── __init__.py
│   └── engine.py            # NormalizationEngine (filter, clamp, sort reading order)
│
├── reconstruction/          # Layout awareness
│   ├── __init__.py
│   └── engine.py            # ReconstructionEngine (row grouping, section detection)
│
├── llm/                     # AI extraction (pluggable)
│   ├── __init__.py
│   ├── base.py              # LLMProvider ABC + registry
│   └── mock_provider.py     # Keyword/regex fallback (always available)
│
├── validators/              # Rule-based checks
│   ├── __init__.py
│   ├── base.py              # Validator ABC
│   └── receipt_validator.py # ReceiptValidator (8 rules, configurable tolerance)
│
├── confidence/              # Provenance scoring
│   ├── __init__.py
│   └── engine.py            # ConfidenceEngine (adjusts scores by validation outcome)
│
├── utils/                   # Shared helpers
│   ├── __init__.py
│   └── helpers.py           # normalize_image_path, load_pdf_pages, parse_date_fuzzy, etc.
│
└── tests/                   # pytest suite (204 tests)
```

---

## Architecture — 9-Stage Pipeline

Every call to `ReceiptOCR.extract()` or `ReceiptPipeline.process()` runs this flow:

```
Input → Preprocess → OCR → Normalize → Reconstruct → LLM → Validate → Confidence → Output
```

Each stage is **individually guarded** — a failure appends to `output.errors` and the pipeline continues with whatever data is available.

### Stage details

| # | Stage | Class | Input | Output |
|---|-------|-------|-------|--------|
| 1 | Load | `normalize_image_path()` | `str \| Path \| bytes \| IO \| PIL.Image` | `PIL.Image.Image` (RGB) |
| 2 | Preprocess | `PreprocessEngine.process()` | RGB image | Transformed image |
| 3 | OCR | `OCRProvider.recognize()` | Transformed image | `list[OCRTextBlock]` |
| 4 | Normalize | `NormalizationEngine.normalize()` | Raw OCR blocks | Normalized blocks (sorted, filtered) |
| 5 | Reconstruct | `ReconstructionEngine.reconstruct()` | Normalized blocks | `ReceiptStructure` (rows, sections) |
| 6 | LLM | `LLMProvider.extract()` | ReceiptStructure + config | `dict[str, Any]` |
| 6.5 | Adapt | `_dict_to_receipt_data()` | Extract dict | `ReceiptData` |
| 7 | Validate | `ReceiptValidator.validate()` | ReceiptData | `ValidationResult` |
| 8 | Confidence | `ConfidenceEngine.compute()` | ReceiptData + validation | Updated ReceiptData |
| 9 | Assemble | `ReceiptPipeline._build_output()` | All intermediates | `ReceiptOutput` |

### Key design principles

1. **Interface-based** — `OCRProvider`, `LLMProvider`, `Validator` are ABCs with registry patterns (`register`/`get`/`create`). Concrete implementations live in their own files and import SDKs only within that file.
2. **Immutable data flow** — Each stage returns a new object. The pipeline never mutates the output of a prior stage. `ConfidenceEngine.compute()` uses `receipt.model_copy(deep=True)`.
3. **Traceability** — `FieldConfidence.original_value` preserves the raw input. `OCRMetadata.raw_output` stores the original OCR blocks. Corrections are never silent.
4. **Schema versioning** — Every `ReceiptOutput` carries `schema_version: "1.0.0"`.
5. **Observability** — `output.timings` records `TimingInfo` for every stage (duration_ms, success, error).
6. **Graceful degradation** — No stage aborts the pipeline. Missing providers, failed OCR, absent LLM — all produce partial results with errors in `output.errors`.

---

## Public API

### Programmatic

```python
from receiptocr import ReceiptOCR, ReceiptConfig

# Instance API
config = ReceiptConfig(provider="mock")
ocr = ReceiptOCR(config)
result = ocr.extract("receipt.jpg")

# One-shot
from receiptocr import extract
result = extract("receipt.jpg", config=ReceiptConfig(provider="tesseract"))
```

### CLI

```bash
receiptocr extract receipt.jpg --provider mock --output result.json
receiptocr validate existing_output.json
```

### Output schema

```json
{
  "schema_version": "1.0.0",
  "receipt": {
    "merchant": { "value": "...", "confidence": 0.95, "source": "llm", "original_value": "..." },
    "date": { "value": "2024-03-15", "confidence": 0.88, "source": "llm" },
    "total": { "value": 100.89, "confidence": 0.92, "source": "llm" },
    "currency": { "value": "TRY", "confidence": 0.90, "source": "llm" },
    "items": [ { "name": "...", "quantity": 2, "unit_price": 12.50, "total_price": 25.00, "raw_text": "..." } ],
    ...
  },
  "validation": {
    "passed": true,
    "rules": { "total_exists": true, "subtotal_tax_sum": true, "items_sum": true, ... },
    "warnings": []
  },
  "ocr": {
    "provider": "mock",
    "provider_version": null,
    "raw_output": [...],
    "normalized_count": 25
  },
  "metadata": {
    "processing_id": "uuid4",
    "input_type": "image:.jpg",
    "image_dimensions": { "width": 800, "height": 600, "mode": "RGB" }
  },
  "timings": [
    { "stage": "load_image", "duration_ms": 12.5, "success": true },
    { "stage": "preprocess", "duration_ms": 45.2, "success": true },
    ...
  ],
  "errors": []
}
```

---

## Configuration Reference

### ReceiptConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `provider` | `str` | `"paddle"` | OCR provider name |
| `llm_provider` | `str \| None` | `None` | LLM provider name (`None` → uses `"mock"`) |
| `llm_model` | `str \| None` | `None` | Model identifier (e.g. `"gpt-4o-mini"`) |
| `preprocess` | `PreprocessConfig` | auto | Sub-config for image preprocessing |
| `validation` | `ValidationConfig` | auto | Sub-config for validation rules |
| `confidence_threshold` | `float` | `0.5` | Minimum confidence to consider a field |
| `timeout` | `float` | `60.0` | Seconds before a stage times out |
| `provider_options` | `dict` | `{}` | Forwarded to OCR provider constructor |
| `llm_options` | `dict` | `{}` | Forwarded to LLM provider |

### PreprocessConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `auto_rotate` | `bool` | `True` | Correct EXIF orientation |
| `deskew` | `bool` | `True` | Correct slight rotation via projection profile |
| `denoise` | `bool` | `True` | Median + Gaussian blur |
| `enhance_contrast` | `bool` | `True` | Boost contrast ×1.3 |
| `crop_edges` | `bool` | `True` | Crop to largest contour |
| `perspective_correct` | `bool` | `True` | Perspective warp via 4-point homography |
| `upscale_min_width` | `int` | `1200` | Scale up images below this width |

### ValidationConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `tolerance` | `float` | `0.02` | Relative tolerance for monetary approximation checks |

---

## Adding a New OCR Provider

1. Create `receiptocr/providers/<name>_provider.py`
2. Import the SDK **only** in that file
3. Subclass `OCRProvider` and implement `name` property and `recognize()` method
4. Decorate with `@OCRProvider.register("<name>")`
5. The `providers/__init__.py` will auto-register it on import

The `recognize()` method **must** return `list[OCRTextBlock]` — never provider-specific types.

---

## Adding a New LLM Provider

Same pattern as OCR providers but subclass `LLMProvider` from `receiptocr/llm/base.py`. The `extract()` method receives a `ReceiptStructure` and `ReceiptConfig`, returns `dict[str, Any]`.

---

## Running Tests

```bash
pytest receiptocr/tests/ -v
pytest receiptocr/tests/ -v --cov=receiptocr --cov-report=term-missing
```

---

## Adding a New Validator

1. Subclass `Validator` from `receiptocr/validators/base.py`
2. Implement `validate(self, receipt: ReceiptData) -> ValidationResult`
3. Return `ValidationResult(passed=bool, rules=dict, warnings=list)`
4. Register it in the pipeline or inject it via `ReceiptPipeline` constructor

---

## Key Files for Common Tasks

| Task | Files to modify |
|------|-----------------|
| Change pipeline flow | `pipeline/engine.py` |
| Add preprocessing step | `preprocess/engine.py` |
| Add OCR provider | `providers/base.py` + new provider file |
| Change output schema | `models/output.py` + `models/receipt.py` |
| Add validation rule | `validators/receipt_validator.py` |
| Adjust confidence logic | `confidence/engine.py` |
| Modify LLM prompt | `llm/mock_provider.py` (or provider file) |
| Change reconstruction heuristics | `reconstruction/engine.py` |

---

## Known Limitations

- **PDF support incomplete**: `normalize_image_path()` does not handle PDFs. `load_pdf_pages()` exists in helpers but is not wired into the pipeline.
- **Cloud providers stubbed**: `cloud-vision` and `azure-ai` are listed in `pyproject.toml` optional deps but no provider implementations exist yet.
- **Mock provider only**: Without `openai` or `anthropic` extras installed, only `MockLLMProvider` (keyword/regex-based) is available.
