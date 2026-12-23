from decimal import Decimal

import pytest
from conftest import make_invoice
from pydantic import ValidationError

from ledger_ai.models import to_decimal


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
