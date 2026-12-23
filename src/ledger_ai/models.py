"""Schema Claude fills in when reading an invoice.

Money is carried as decimal strings ("1234.50") rather than floats so that
reconciliation can use exact Decimal arithmetic.

Dates are copied as printed (`date_printed`) and converted in code: copying is
easy for a model, while converting "30/10/26" to ISO is where models without a
reasoning phase give up and return null.
"""

import datetime as dt
import re
from decimal import Decimal
from typing import Annotated, Self

from pydantic import BaseModel, Field, model_validator

AMOUNT_HINT = (
    "Plain decimal string with a '.' separator and no currency symbol or "
    "thousands separators, e.g. '1234.50'. Negative for credits/discounts "
    "only where the field says so."
)


# Optional minus, digits (optionally grouped with commas: 1,234), optional decimals.
# Rejects currency symbols, NaN/Infinity, exponents and European "1.234,50".
AMOUNT_PATTERN = r"^-?(\d+|\d{1,3}(,\d{3})+)(\.\d+)?$"
_AMOUNT_RE = re.compile(AMOUNT_PATTERN)

Amount = Annotated[str, Field(pattern=AMOUNT_PATTERN)]


def to_decimal(value: str | None) -> Decimal:
    """Parse an amount string; None/empty means zero."""
    if value is None or not value.strip():
        return Decimal("0")
    value = value.strip()
    if not _AMOUNT_RE.match(value):
        raise ValueError(f"not a decimal amount: {value!r}")
    return Decimal(value.replace(",", ""))


MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
# Years must be exactly 2 or 4 digits: OCR noise like "30/10/2A" must not become 2002.
_NUMERIC_DATE = re.compile(r"(?<!\d)(\d{4}|\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})(?![\dA-Za-z])")
_DAY_MONTH_NAME = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?[\s,/.-]*([a-z]{3})[a-z]*\.?[\s,/.-]*(\d{2,4})")
_MONTH_NAME_DAY = re.compile(r"([a-z]{3})[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{2,4})")


def _make_date(year: int, month: int, day: int) -> dt.date | None:
    if year < 100:
        year += 2000
    try:
        return dt.date(year, month, day)
    except ValueError:
        return None


def parse_printed_date(text: str | None) -> dt.date | None:
    """Read a date as printed on an Indian receipt: day first, 2- or 4-digit year.

    Handles 30/10/26, 30-10-2026, 30.10.2026, 2026-10-30, 30 Oct 2026,
    30-Oct-26 and Oct 30, 2026. Month-first (10/30/2026) is used only when
    day-first is impossible. Returns None when no date can be read.
    """
    if not text:
        return None
    text = text.lower()
    if m := _NUMERIC_DATE.search(text):
        a, b, c = (int(g) for g in m.groups())
        if len(m.group(1)) == 4:  # ISO: year first
            return _make_date(a, b, c)
        return _make_date(c, b, a) or _make_date(c, a, b)
    for pattern, order in ((_DAY_MONTH_NAME, "dmy"), (_MONTH_NAME_DAY, "mdy")):
        if m := pattern.search(text):
            parts = dict(zip(order, m.groups(), strict=True))
            month = MONTHS.get(parts["m"])
            if month:
                return _make_date(int(parts["y"]), month, int(parts["d"]))
    return None


class LineItem(BaseModel):
    description: str
    quantity: Amount | None = Field(None, description="Quantity as printed; null if not shown. " + AMOUNT_HINT)
    unit_price: Amount | None = Field(None, description="Price per unit; null if not shown. " + AMOUNT_HINT)
    amount: Amount = Field(description="Line total as printed on the invoice. " + AMOUNT_HINT)


class Charge(BaseModel):
    """A tax, fee, shipping charge or discount applied after line items."""

    label: str = Field(description="Label as printed, e.g. 'VAT 20%', 'Shipping', 'Promo SAVE10'")
    amount: Amount = Field(description="Positive number; the field it lives in determines its sign. " + AMOUNT_HINT)


class Invoice(BaseModel):
    vendor: str = Field(description="Seller / merchant name")
    # Required but nullable: a schema-constrained server writes required fields
    # first and lets the model skip optional ones, and models skip these header
    # fields when they come after the item list. null is still allowed.
    invoice_number: str | None = Field(description="Invoice/bill number as printed; null if none")
    date_printed: str | None = Field(
        description="Invoice/bill date copied exactly as printed, e.g. '30/10/26' or '25-Oct-2026'; null if none"
    )
    invoice_date: str | None = Field(
        None, description="Leave null: filled in from date_printed. ISO 8601 (YYYY-MM-DD) if you set it."
    )
    due_date: str | None = Field(None, description="ISO 8601 date (YYYY-MM-DD)")
    currency: str = Field(description="ISO 4217 code, e.g. 'USD', 'INR', 'EUR'")
    line_items: list[LineItem]
    subtotal: Amount | None = Field(
        None, description="Subtotal as printed; null if the invoice shows none. " + AMOUNT_HINT
    )
    discounts: list[Charge] = Field(
        default_factory=list, description="Discounts applied after line items, not already netted into line amounts"
    )
    taxes: list[Charge] = Field(default_factory=list)
    fees: list[Charge] = Field(
        default_factory=list, description="Shipping, handling, service fees, tips, rounding adjustments"
    )
    total: Amount = Field(
        description="Amount payable after the printed discounts and round-off (not the MRP or gross total). "
        + AMOUNT_HINT
    )
    notes: str | None = Field(None, description="Anything ambiguous or unreadable on the invoice")

    @model_validator(mode="after")
    def _normalise_date(self) -> Self:
        """Derive invoice_date from the printed date (or tidy the model's own value) as ISO 8601."""
        parsed = parse_printed_date(self.date_printed) or parse_printed_date(self.invoice_date)
        self.invoice_date = parsed.isoformat() if parsed else None
        return self
