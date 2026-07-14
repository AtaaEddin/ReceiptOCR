"""Convert ReceiptOutput into a template-friendly dict structure."""

from __future__ import annotations

from typing import Any

from receiptocr.models.output import ReceiptOutput
from receiptocr.models.receipt import ReceiptData


def render_output(output: ReceiptOutput) -> dict[str, Any]:
    """Flatten ReceiptOutput into a dict safe for Jinja2 templates."""
    return {
        "schema_version": output.schema_version,
        "receipt": _render_receipt_data(output.receipt),
        "validation": {
            "passed": output.validation.passed,
            "rules": output.validation.rules,
            "warnings": output.validation.warnings,
        },
        "ocr": {
            "provider": output.ocr.provider,
            "provider_version": output.ocr.provider_version,
            "normalized_count": output.ocr.normalized_count,
        },
        "metadata": output.metadata,
        "timings": [
            {
                "stage": t.stage,
                "duration_ms": t.duration_ms,
                "success": t.success,
                "error": t.error,
            }
            for t in output.timings
        ],
        "errors": output.errors,
    }


def _render_receipt_data(data: ReceiptData) -> dict[str, Any]:
    """Convert ReceiptData fields to simple dicts for templates."""
    scalar_fields = [
        "merchant",
        "address",
        "date",
        "time",
        "currency",
        "subtotal",
        "tax",
        "tax_rate",
        "total",
        "payment_method",
        "tips",
        "discount",
        "receipt_number",
    ]
    result: dict[str, Any] = {}
    for field_name in scalar_fields:
        fc = getattr(data, field_name, None)
        if fc is not None:
            result[field_name] = {
                "value": fc.value,
                "confidence": fc.confidence,
                "source": fc.source,
                "original_value": fc.original_value,
            }
        else:
            result[field_name] = None
    result["line_items"] = [
        {
            "name": i.name,
            "quantity": i.quantity,
            "unit_price": i.unit_price,
            "total_price": i.total_price,
            "raw_text": i.raw_text,
        }
        for i in data.items
    ]
    return result
