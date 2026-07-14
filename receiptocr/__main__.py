"""Command-line interface for ReceiptOCR.

Run directly::

    python -m receiptocr extract receipt.jpg
    python -m receiptocr validate result.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from receiptocr import __version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="receiptocr",
        description="Turn any receipt image into validated, structured JSON.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    sub = parser.add_subparsers(dest="command", help="Available commands")

    # --- extract -------------------------------------------------------------
    ext = sub.add_parser("extract", help="Extract structured data from a receipt image")
    ext.add_argument("source", help="Path to a receipt image (jpg, png, pdf, ...)")
    ext.add_argument(
        "--provider",
        default="paddle",
        help="OCR provider to use (default: paddle)",
    )
    ext.add_argument(
        "--llm-provider",
        default=None,
        help="LLM provider for AI extraction (optional)",
    )
    ext.add_argument(
        "--output",
        "-o",
        default=None,
        help="Write JSON output to this file (default: stdout)",
    )
    ext.add_argument(
        "--pretty",
        action="store_true",
        default=True,
        help="Pretty-print JSON output (default: true)",
    )

    # --- validate ------------------------------------------------------------
    val = sub.add_parser("validate", help="Validate a previously extracted receipt JSON")
    val.add_argument("data_file", help="Path to a JSON file containing receipt data")

    return parser


def cmd_extract(args: argparse.Namespace) -> int:
    """Handle the ``extract`` sub-command."""
    from receiptocr import ReceiptConfig, ReceiptOCR

    source = Path(args.source)
    if not source.exists():
        print(f"Error: file not found: {source}", file=sys.stderr)
        return 1

    config = ReceiptConfig(
        provider=args.provider,
        llm_provider=args.llm_provider,
    )

    try:
        ocr = ReceiptOCR(config)
        result = ocr.extract(source)
    except Exception as exc:
        print(f"Extraction failed: {exc}", file=sys.stderr)
        return 1

    output_json = result.model_dump(mode="json")

    if args.output:
        Path(args.output).write_text(json.dumps(output_json, indent=2, ensure_ascii=False))
        print(f"Result written to {args.output}")
    else:
        print(json.dumps(output_json, indent=2 if args.pretty else None, ensure_ascii=False))

    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Handle the ``validate`` sub-command."""
    from receiptocr.models.output import ReceiptOutput
    from receiptocr.validators import DefaultValidator

    data_path = Path(args.data_file)
    if not data_path.exists():
        print(f"Error: file not found: {data_path}", file=sys.stderr)
        return 1

    try:
        raw = json.loads(data_path.read_text())
    except json.JSONDecodeError as exc:
        print(f"Invalid JSON: {exc}", file=sys.stderr)
        return 1

    # Support both full ReceiptOutput and raw receipt data
    if "receipt" in raw and "validation" in raw:
        output = ReceiptOutput.model_validate(raw)
        receipt_data = output.receipt
    else:
        from receiptocr.models.receipt import ReceiptData

        receipt_data = ReceiptData.model_validate(raw)

    validator = DefaultValidator()
    result = validator.validate(receipt_data)

    print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 0 if result.passed else 2


def cli() -> None:
    """Main CLI entry-point."""
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    handlers = {
        "extract": cmd_extract,
        "validate": cmd_validate,
    }

    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    sys.exit(handler(args))


if __name__ == "__main__":
    cli()
