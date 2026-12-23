"""Deterministic arithmetic checks on an extracted invoice.

The model reads the document; this module decides whether the numbers add up.
"""

from dataclasses import dataclass, field
from decimal import Decimal

from ledger_ai.models import Invoice, to_decimal

DEFAULT_TOLERANCE = Decimal("0.01")
# Shops round the bill to a whole rupee, often without printing a round-off line.
MAX_IMPLIED_ROUND_OFF = Decimal("1.00")


@dataclass
class Reconciliation:
    lines_sum: Decimal
    subtotal: Decimal
    discounts: Decimal
    taxes: Decimal
    fees: Decimal
    computed_total: Decimal
    stated_total: Decimal
    round_off: Decimal = Decimal("0")  # implied rounding to a whole rupee (stated - computed)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def reconcile(invoice: Invoice, tolerance: Decimal = DEFAULT_TOLERANCE) -> Reconciliation:
    problems: list[str] = []

    def close(a: Decimal, b: Decimal) -> bool:
        return abs(a - b) <= tolerance

    for i, item in enumerate(invoice.line_items, 1):
        if item.quantity is None or item.unit_price is None:
            continue
        expected = to_decimal(item.quantity) * to_decimal(item.unit_price)
        if not close(expected, to_decimal(item.amount)):
            problems.append(
                f"line {i} ({item.description!r}): {item.quantity} x {item.unit_price} "
                f"= {expected}, but amount is {item.amount}"
            )

    lines_sum = sum((to_decimal(li.amount) for li in invoice.line_items), Decimal("0"))
    discounts = sum((abs(to_decimal(c.amount)) for c in invoice.discounts), Decimal("0"))
    taxes = sum((to_decimal(c.amount) for c in invoice.taxes), Decimal("0"))
    fees = sum((to_decimal(c.amount) for c in invoice.fees), Decimal("0"))

    if invoice.subtotal is not None:
        subtotal = to_decimal(invoice.subtotal)
        if not close(lines_sum, subtotal):
            problems.append(f"line items sum to {lines_sum}, but subtotal is {subtotal}")
    else:
        subtotal = lines_sum

    stated_total = to_decimal(invoice.total)
    computed_total = subtotal - discounts + taxes + fees
    round_off = Decimal("0")
    gap = stated_total - computed_total
    if not close(computed_total, stated_total) and stated_total == stated_total.to_integral_value():
        if abs(gap) < MAX_IMPLIED_ROUND_OFF:
            round_off = gap
    if not close(computed_total + round_off, stated_total):
        problems.append(
            f"subtotal {subtotal} - discounts {discounts} + taxes {taxes} + fees {fees} "
            f"= {computed_total}, but total is {stated_total} "
            f"(off by {stated_total - computed_total})"
        )

    return Reconciliation(
        lines_sum=lines_sum,
        subtotal=subtotal,
        discounts=discounts,
        taxes=taxes,
        fees=fees,
        computed_total=computed_total,
        stated_total=stated_total,
        round_off=round_off,
        problems=problems,
    )
