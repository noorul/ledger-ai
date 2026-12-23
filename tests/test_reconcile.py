from decimal import Decimal

from ledger_ai.models import Charge, Invoice, LineItem
from ledger_ai.reconcile import reconcile


def make_invoice(**overrides) -> Invoice:
    fields = dict(
        vendor="Acme",
        invoice_number=None,
        date_printed=None,
        currency="USD",
        line_items=[
            LineItem(description="Widget", quantity="2", unit_price="10.00", amount="20.00"),
            LineItem(description="Gadget", quantity="1", unit_price="5.50", amount="5.50"),
        ],
        subtotal="25.50",
        discounts=[Charge(label="Promo", amount="2.50")],
        taxes=[Charge(label="Sales tax 8%", amount="1.84")],
        fees=[Charge(label="Shipping", amount="4.00")],
        total="28.84",
    )
    fields.update(overrides)
    return Invoice(**fields)


def test_balanced_invoice_reconciles():
    rec = reconcile(make_invoice())
    assert rec.ok, rec.problems
    assert rec.computed_total == Decimal("28.84")


def test_negative_discount_is_treated_as_deduction():
    rec = reconcile(make_invoice(discounts=[Charge(label="Promo", amount="-2.50")]))
    assert rec.ok, rec.problems


def test_wrong_total_is_reported():
    rec = reconcile(make_invoice(total="30.00"))
    assert not rec.ok
    assert "off by 1.16" in rec.problems[0]


def test_line_math_mismatch_is_reported():
    items = [LineItem(description="Widget", quantity="3", unit_price="10.00", amount="20.00")]
    rec = reconcile(make_invoice(line_items=items, subtotal="20.00", total="23.34"))
    assert any("line 1" in p for p in rec.problems)


def test_subtotal_mismatch_is_reported():
    rec = reconcile(make_invoice(subtotal="26.00", total="29.34"))
    assert any("subtotal is 26.00" in p for p in rec.problems)


def test_missing_subtotal_and_quantities_fall_back_to_line_sum():
    items = [LineItem(description="Service", amount="100.00")]
    rec = reconcile(make_invoice(line_items=items, subtotal=None, discounts=[], taxes=[], fees=[], total="100.00"))
    assert rec.ok, rec.problems


def test_amounts_with_thousands_separators_parse():
    items = [LineItem(description="Laptop", amount="1,200.00")]
    rec = reconcile(
        make_invoice(line_items=items, subtotal="1200.00", discounts=[], taxes=[], fees=[], total="1,200.00")
    )
    assert rec.ok, rec.problems
