"""Schema Claude fills in when reading an invoice.

Money is carried as decimal strings ("1234.50") rather than floats so that
reconciliation can use exact Decimal arithmetic.
"""

import re
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, Field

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
    invoice_number: str | None = None
    invoice_date: str | None = Field(None, description="ISO 8601 date (YYYY-MM-DD)")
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
