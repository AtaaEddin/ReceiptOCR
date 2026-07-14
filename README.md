# ReceiptOCR

Turn any receipt image into validated, structured JSON using OCR, document understanding, AI extraction, and rule-based validation.

## Installation

```bash
pip install receiptocr
```

### Optional extras

```bash
pip install receiptocr[paddle]       # PaddleOCR backend
pip install receiptocr[tesseract]    # Tesseract backend
pip install receiptocr[easyocr]      # EasyOCR backend
pip install receiptocr[pdf]          # PDF support
pip install receiptocr[llm-openai]   # OpenAI LLM extraction
pip install receiptocr[dev]          # Development tools
pip install receiptocr[full]         # Everything
```

## Quick Start

```python
from receiptocr import ReceiptOCR, ReceiptConfig

config = ReceiptConfig(provider="paddle")
ocr = ReceiptOCR(config)
result = ocr.extract("receipt.jpg")
print(result.model_dump_json(indent=2))
```

## CLI

```bash
receiptocr extract receipt.jpg
receiptocr extract receipt.jpg --provider tesseract --output result.json
receiptocr validate result.json
```

## Architecture

```
Input Layer → Image Preprocessing → OCR Provider → OCR Normalization
→ Receipt Reconstruction → LLM Extraction → Business Validation
→ Confidence Scoring → Final Structured JSON
```

## License

MIT
