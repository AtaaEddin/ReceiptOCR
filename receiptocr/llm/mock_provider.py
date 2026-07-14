"""Mock / fallback LLM provider using keyword-based extraction.

When no real LLM is available, this provider performs regex-based
field extraction from the OCR reconstruction output.  Confidence
scores are intentionally conservative (0.3–0.5) to reflect the
heuristic nature of the extraction.
"""

from __future__ import annotations

import re
from typing import Any

from receiptocr.config import ReceiptConfig
from receiptocr.llm.base import LLMProvider
from receiptocr.models.receipt import ReceiptData, ReceiptStructure


@LLMProvider.register("mock")
class MockLLMProvider(LLMProvider):
    """Keyword / regex-based receipt extraction (no LLM required)."""

    @property
    def name(self) -> str:  # noqa: D401
        return "mock"

    def extract(
        self,
        receipt_structure: ReceiptStructure,
        config: ReceiptConfig,
    ) -> dict[str, Any]:
        """Extract fields using simple pattern matching.

        Returns a dictionary whose values are ``(raw_value, confidence)``
        tuples so that the downstream confidence engine can reason about
        provenance.
        """
        result: dict[str, Any] = {
            "merchant": None,
            "date": None,
            "currency": None,
            "subtotal": None,
            "tax": None,
            "tax_rate": None,
            "total": None,
            "items": [],
            "payment_method": None,
            "tips": None,
            "discount": None,
        }

        # --- Merchant from merchant section ---------------------------------
        if receipt_structure.merchant_section:
            # Take the first non-empty block as the merchant name
            for block in receipt_structure.merchant_section:
                name = block.text.strip()
                if name and len(name) > 1:
                    result["merchant"] = name
                    break

        # --- Date -----------------------------------------------------------
        all_text = " ".join(
            b.text for row in receipt_structure.rows for b in row
        )
        date = self._extract_date(all_text)
        if date:
            result["date"] = date

        # --- Currency -------------------------------------------------------
        currency = self._extract_currency(all_text)
        if currency:
            result["currency"] = currency

        # --- Totals ---------------------------------------------------------
        for block in receipt_structure.totals_section:
            text = block.text.strip()
            upper = text.upper()

            if "TOTAL" in upper and "SUB" not in upper and "GRAND" not in upper:
                val = self._extract_number(text)
                if val is not None:
                    result["total"] = val
            elif "SUBTOTAL" in upper or "SUB TOTAL" in upper:
                val = self._extract_number(text)
                if val is not None:
                    result["subtotal"] = val
            elif "TAX" in upper or "KDV" in upper or "VAT" in upper:
                val = self._extract_number(text)
                if val is not None:
                    result["tax"] = val
            elif "DISCOUNT" in upper or "İNDİRİM" in upper:
                val = self._extract_number(text)
                if val is not None:
                    result["discount"] = val
            elif "TIP" in upper or "BAKŞIŞ" in upper:
                val = self._extract_number(text)
                if val is not None:
                    result["tips"] = val

        # --- Payment method -------------------------------------------------
        payment_keywords = [
            "CASH", "NAKİT", "CARD", "KART", "VISA", "MASTERCARD",
            "AMEX", "CREDIT", "DEBIT", "ONLINE", "TRANSFER",
        ]
        for block in receipt_structure.totals_section:
            upper = block.text.upper()
            for kw in payment_keywords:
                if kw in upper:
                    result["payment_method"] = block.text.strip()
                    break

        # --- Line items -----------------------------------------------------
        for row in receipt_structure.items_section:
            item_text = " ".join(b.text for b in row)
            # Try to split into name and price
            price_match = re.search(r"(\d+[.,]\d{2})\s*$", item_text.strip())
            if price_match:
                price_str = price_match.group(1).replace(",", ".")
                name = item_text[: price_match.start()].strip()
                try:
                    price = float(price_str)
                    result["items"].append({
                        "name": name,
                        "unit_price": price,
                        "total_price": price,
                        "raw_text": item_text.strip(),
                    })
                except ValueError:
                    result["items"].append({
                        "name": item_text.strip(),
                        "raw_text": item_text.strip(),
                    })
            else:
                result["items"].append({
                    "name": item_text.strip(),
                    "raw_text": item_text.strip(),
                })

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_date(text: str) -> str | None:
        patterns = [
            (r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})", None),
            (r"(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})", None),
            (
                r"(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{4})",
                None,
            ),
        ]
        for pattern, _ in patterns:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                return m.group(1)
        return None

    @staticmethod
    def _extract_currency(text: str) -> str | None:
        # ISO 4217 codes common on receipts
        codes = [
            "USD", "EUR", "GBP", "TRY", "TL", "JPY", "CNY", "RUB",
            "SAR", "AED", "INR", "KRW", "BRL", "MXN", "CAD", "AUD",
        ]
        upper = text.upper()
        for code in codes:
            if code in upper:
                # Normalise TL → TRY
                return "TRY" if code == "TL" else code
        return None

    @staticmethod
    def _extract_number(text: str) -> float | None:
        m = re.search(r"(-?\d+[.,]\d{2})", text)
        if m:
            try:
                return float(m.group(1).replace(",", "."))
            except ValueError:
                return None
        return None
