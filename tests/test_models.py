from decimal import Decimal

import pytest
from conftest import make_invoice
from pydantic import ValidationError

from ledger_ai.models import parse_printed_date, to_decimal


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_amount_is_zero(value):
    assert to_decimal(value) == Decimal("0")


def test_amount_is_parsed_exactly():
    assert to_decimal(" 1,234.50 ") == Decimal("1234.50")


def test_non_numeric_amount_is_rejected():
    with pytest.raises(ValueError, match="not a decimal amount"):
        to_decimal("₹180")


@pytest.mark.parametrize("value", ["1.234,50", "NaN", "Infinity", "1e3", "12.", "--5"])
def test_ambiguous_or_special_amounts_are_rejected(value):
    with pytest.raises(ValueError):
        to_decimal(value)


@pytest.mark.parametrize("value", ["-2.50", "0.69", "1,234.50", "1200"])
def test_schema_accepts_plain_amounts(value):
    assert make_invoice(total=value).total == value


@pytest.mark.parametrize("value", ["₹180", "NaN", "1.234,50", "1e3"])
def test_schema_rejects_malformed_amounts(value):
    with pytest.raises(ValidationError, match="should match pattern"):
        make_invoice(total=value)


# --- dates: copied as printed, converted in code -------------------------------------


@pytest.mark.parametrize(
    ("printed", "iso"),
    [
        ("30/10/26", "2026-10-30"),
        ("Date : 21/10/2026", "2026-10-21"),
        ("30.10.2026", "2026-10-30"),
        ("30-10-2026", "2026-10-30"),
        ("Invoice Date : 2026-10-04", "2026-10-04"),
        ("25-Oct-2026", "2026-10-25"),
        ("30th October 2026", "2026-10-30"),
        ("Oct 25, 2026", "2026-10-25"),
        ("Sept. 3, 26", "2026-09-03"),
        ("10/25/2026", "2026-10-25"),  # day-first is impossible, so month-first
        ("01/02/2026", "2026-02-01"),  # ambiguous: day first, as printed in India
    ],
)
def test_printed_dates(printed, iso):
    assert parse_printed_date(printed).isoformat() == iso


@pytest.mark.parametrize(
    "printed",
    [None, "", "no date here", "31/02/2026", "45/45/2026", "31 Foo 2026", "30/10/2A", "30/10/202", "12345/10/26"],
)
def test_unreadable_dates(printed):
    assert parse_printed_date(printed) is None


def test_invoice_date_comes_from_the_printed_date():
    assert make_invoice(date_printed="30/10/26", invoice_date=None).invoice_date == "2026-10-30"
    # The printed date wins over a model-supplied ISO date...
    assert make_invoice(date_printed="30/10/26", invoice_date="2026-01-01").invoice_date == "2026-10-30"
    # ...a model-supplied date in another format is tidied...
    assert make_invoice(date_printed=None, invoice_date="21/10/2026").invoice_date == "2026-10-21"
    # ...and anything unreadable becomes None rather than a bad date.
    assert make_invoice(date_printed="smudged", invoice_date="yesterday").invoice_date is None
