from decimal import Decimal

import pytest

from ledger_ai.evals import date_matches, expected_from_postings, match_amounts, score_case
from ledger_ai.journal import read_journal
from ledger_ai.models import Invoice, LineItem

JOURNAL = """\
2026/10/22 * Other
    Expenses:Food:Restaurant               INR 55.00
    Assets:Wallet

2026/10/23=2026/10/24 * CORNER GROCERY
    Expenses:Food:Grocery:Fruit           INR 180.10  ;; Apples x20 (bill 21/10)
    Expenses:Food:Grocery:Milk             INR 66.00  ;; Whole milk x3
    Expenses:Food:Grocery                  INR -0.10  ;; Round off
    Expenses:Food:Grocery:Milk          INR 1,088.00  ;; Milk x4
    Income:StoreDiscount                 INR -10.00  ;; Loyalty points redeemed
    Liabilities:CreditCard
"""


def journal(tmp_path):
    path = tmp_path / "j.dat"
    path.write_text(JOURNAL)
    return read_journal(path)


def test_read_journal(tmp_path):
    txns = journal(tmp_path)
    assert [t.payee for t in txns] == ["Other", "CORNER GROCERY"]
    grocery = txns[1]
    assert grocery.line == 5 and str(grocery.aux_date) == "2026-10-24"
    assert grocery.postings[3].amount == Decimal("1088.00")
    assert grocery.postings[0].note == "Apples x20 (bill 21/10)"
    assert grocery.postings[-1].amount is None
    assert grocery.balancing_amount() == Decimal("-1324.00")


def test_expected_uses_only_included_postings(tmp_path):
    grocery = journal(tmp_path)[1]
    exp = expected_from_postings(grocery, [0, 1, 2, 4])
    assert exp["total"] == "236.00"
    assert [i["amount"] for i in exp["items"]] == ["180.10", "66.00"]
    assert [a["amount"] for a in exp["adjustments"]] == ["-0.10"]
    assert [d["amount"] for d in exp["discounts"]] == ["-10.00"]


def test_match_amounts_is_a_multiset_match():
    tp, extra, missing = match_amounts([Decimal("10"), Decimal("10"), Decimal("5")], [Decimal("10"), Decimal("7")])
    assert tp == 1 and extra == [Decimal("10"), Decimal("5")] and missing == [Decimal("7")]


def test_score_case():
    case = {
        "id": "x",
        "date": "2026-10-23",
        "expected": {
            "total": "246.00",
            "items": [{"amount": "180.10", "note": "Egg"}, {"amount": "66.00", "note": "Milk"}],
        },
    }
    inv = Invoice(
        vendor="L",
        invoice_number=None,
        date_printed=None,
        currency="INR",
        total="246.00",
        line_items=[LineItem(description="Egg", amount="180.10")],
    )
    s = score_case(case, inv, reconciled=True, seconds=1.0)
    assert s.total_ok and s.items_tp == 1 and s.items_fn == 1 and not s.exact
    assert "missing items 66.00 (Milk)" in s.detail
    assert not s.date_ok and "date missing (journal 2026-10-23)" in s.detail


@pytest.mark.parametrize(
    ("invoice_date", "ok"),
    [
        ("2026-10-23", True),  # same day
        ("2026-10-13", True),  # 10 days before: posted later (credit bill, statement)
        ("2026-10-24", True),  # a day after: time zones, late-night bills
        ("2026-10-12", False),  # too early
        ("2026-10-25", False),  # after the entry
        (None, False),
    ],
)
def test_date_must_be_near_the_journal_entry(invoice_date, ok):
    assert date_matches(invoice_date, "2026-10-23") is ok


def test_include_of_posting_without_amount_is_reported(tmp_path):
    grocery = journal(tmp_path)[1]
    elided = len(grocery.postings) - 1  # the payment posting has no amount
    with pytest.raises(ValueError, match=str(elided)):
        expected_from_postings(grocery, [0, elided])
