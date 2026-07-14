"""Receipt reconstruction engine.

Transforms flat OCR text blocks into a structured receipt layout by
grouping blocks into rows and detecting logical sections (merchant,
items, totals, date).
"""

from __future__ import annotations

import re

from receiptocr.models.receipt import OCRTextBlock, ReceiptStructure


class ReconstructionEngine:
    """Group OCR blocks into rows and detect receipt sections.

    Parameters
    ----------
    row_threshold:
        Maximum vertical distance (in pixels) between two block centres
        for them to be considered on the same row.
    """

    def __init__(self, row_threshold: float = 10.0) -> None:
        self.row_threshold = row_threshold

    def reconstruct(self, ocr_blocks: list[OCRTextBlock]) -> ReceiptStructure:
        """Analyse *ocr_blocks* and return a :class:`ReceiptStructure`.

        1. **Row grouping** — cluster blocks whose y-centres are within
           *row_threshold* pixels.
        2. **Row sorting** — within each row, sort left-to-right.
        3. **Section detection** — label rows as merchant, items, totals,
           or date based on positional heuristics and regex patterns.
        """
        if not ocr_blocks:
            return ReceiptStructure()

        # --- Step 1: group into rows ----------------------------------------
        rows = self._group_rows(ocr_blocks)

        # --- Step 2: detect sections ----------------------------------------
        merchant_section: list[OCRTextBlock] = []
        items_section: list[list[OCRTextBlock]] = []
        totals_section: list[OCRTextBlock] = []
        date_section: list[OCRTextBlock] = []

        total_rows = len(rows)

        for idx, row in enumerate(rows):
            row_text = " ".join(b.text for b in row).upper()

            if self._is_date_row(row_text):
                date_section.extend(row)
            elif self._is_totals_row(row_text):
                totals_section.extend(row)
            elif self._has_price_pattern(row_text) and idx > max(1, total_rows // 4):
                # Items typically appear after the first few rows
                items_section.append(row)
            elif idx < min(3, max(1, total_rows // 3)):
                # First 2–3 rows → merchant section
                merchant_section.extend(row)
            elif self._has_price_pattern(row_text):
                # Fallback: any row with a price pattern in the middle
                items_section.append(row)

        return ReceiptStructure(
            rows=rows,
            merchant_section=merchant_section,
            items_section=items_section,
            totals_section=totals_section,
            date_section=date_section,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _group_rows(self, blocks: list[OCRTextBlock]) -> list[list[OCRTextBlock]]:
        """Cluster blocks into horizontal rows by y-centre proximity."""
        # Extract y-centres
        entries: list[tuple[float, OCRTextBlock]] = []
        for b in blocks:
            yc = self._y_center(b)
            entries.append((yc, b))

        entries.sort(key=lambda e: e[0])

        rows: list[list[OCRTextBlock]] = []
        current_row: list[OCRTextBlock] = []
        current_yc: float | None = None

        for yc, block in entries:
            if current_yc is None:
                current_yc = yc
                current_row = [block]
            elif abs(yc - current_yc) <= self.row_threshold:
                current_row.append(block)
            else:
                # Sort current row left-to-right
                current_row.sort(key=lambda b: self._x_left(b))
                rows.append(current_row)
                current_yc = yc
                current_row = [block]

        if current_row:
            current_row.sort(key=lambda b: self._x_left(b))
            rows.append(current_row)

        return rows

    @staticmethod
    def _y_center(block: OCRTextBlock) -> float:
        if block.bbox and len(block.bbox) >= 8:
            # [x1,y1, x2,y2, x3,y3, x4,y4]
            return (block.bbox[1] + block.bbox[3] + block.bbox[5] + block.bbox[7]) / 4.0
        if block.bbox and len(block.bbox) >= 4:
            return (block.bbox[1] + block.bbox[3]) / 2.0
        return 0.0

    @staticmethod
    def _x_left(block: OCRTextBlock) -> float:
        if block.bbox and len(block.bbox) >= 2:
            return block.bbox[0]
        return 0.0

    @staticmethod
    def _is_totals_row(text: str) -> bool:
        keywords = [
            "TOTAL", "SUBTOTAL", "SUB TOTAL", "GRAND TOTAL",
            "TAX", "VAT", "KDV", "İNDİRİM", "DISCOUNT",
            "NET", "AMOUNT", "SUMMARY",
        ]
        return any(kw in text for kw in keywords)

    @staticmethod
    def _is_date_row(text: str) -> bool:
        # Common date patterns: 2024-01-15, 15/01/2024, Jan 15 2024, etc.
        patterns = [
            r"\d{4}[-/]\d{1,2}[-/]\d{1,2}",        # 2024-01-15
            r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}",       # 15/01/2024
            r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)",  # 15 Jan
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}",  # Jan 15
            r"\d{1,2}\s+(?:OCA|ŞUB|MAR|NİS|MAY|HAZ|TEM|AĞU|EYL|EKİ|KAS|ARA)",  # Turkish months
        ]
        return any(re.search(p, text, re.IGNORECASE) for p in patterns)

    @staticmethod
    def _has_price_pattern(text: str) -> bool:
        """Check if the row text contains a price-like pattern."""
        return bool(re.search(r"\d+[.,]\d{2}", text))
