"""Drafting ledger entries from a small made-up journal."""

import json
import shutil
from datetime import date
from decimal import Decimal

import pytest
from conftest import make_invoice

from ledger_ai import cli, entry
from ledger_ai.entry import (
    UNCATEGORIZED,
    Draft,
    History,
    Posting,
    choose_account,
    choose_payee,
    draft_entry,
    note_for,
    validate,
    words,
)
from ledger_ai.extract import ExtractionResult
from ledger_ai.models import Charge, LineItem
from ledger_ai.reconcile import reconcile

DECLARATIONS = """\
commodity INR
account Expenses:Food:Grocery
account Expenses:Food:Grocery:Snacks
account Expenses:Food:Grocery:Chocolate
account Expenses:Food:Grocery:Water
account Expenses:Food:Water
account Expenses:Food:Handling
account Expenses:Hygiene:Vicks
account Expenses:Treat
account Expenses:Gift:Mani
account Expenses:Uncategorized
account Liabilities:CreditCard
account Assets:Bank
"""

JOURNAL = """\
include declarations.dat
include missing.dat

2026/10/01 * CORNER GROCERY
    Expenses:Food:Grocery:Snacks           INR 50.00  ;; Lay's West Indies hot n sweet chilli x2
    Expenses:Food:Grocery:Snacks           INR 25.00  ;; Lays west indies chilli
    Expenses:Food:Grocery:Chocolate        INR 10.00  ;; Milky Bar 18g
    Expenses:Food:Grocery:Snacks           INR 10.00  ;; Milky Bar 18g
    Liabilities:CreditCard

2026/10/05 * CORNER GROCERY
    Expenses:Food:Grocery:Snacks           INR 30.00  ;; Lays West Indies 48g
    Liabilities:CreditCard

2026/10/06 * Corner Grocery
    Expenses:Food:Grocery:Chocolate        INR 10.00  ;; Milky bar
    Assets:Bank

2026/10/23 * CORNER GROCERY
    Expenses:Food:Grocery:Snacks          INR 280.00
    Liabilities:CreditCard

2026/10/24 * Corner Grocery
    Expenses:Food:Grocery:Snacks           INR 30.00  ;; Good Day biscuits
    Expenses:Food:Grocery:Chocolate        INR 30.00  ;; Good Day choco biscuits
    Assets:Bank                           INR -60.00
"""


@pytest.fixture
def journal(tmp_path):
    (tmp_path / "declarations.dat").write_text(DECLARATIONS)
    path = tmp_path / "accounts.dat"
    path.write_text(JOURNAL)
    return path


@pytest.fixture
def history(journal):
    return History.load(journal)


# --- matching items to accounts ----------------------------------------------------------


def test_words_ignore_sizes_counts_and_apostrophes():
    assert words("LAY'S West Indies 48G x2 & the 1.5 L") == {"lays", "west", "indies"}


def test_account_from_agreeing_history(history):
    assert choose_account("LAYS WEST INDIES HOT & SWEET CHILLI 48G", history) == ("Expenses:Food:Grocery:Snacks", "")


def test_two_thirds_agreement_is_enough(history):
    assert choose_account("NESTLE MILKY BAR 18G", history) == ("Expenses:Food:Grocery:Chocolate", "")  # 2 of 3


def test_disagreeing_history_is_uncategorized(history):
    account, reason = choose_account("BRITANNIA GOOD DAY BISCUITS", history)
    assert account == UNCATEGORIZED and reason == "past accounts disagree, Snacks 1 / Chocolate 1"


def test_new_item_can_match_an_account_name(history):
    assert choose_account("VICKS VAPORUB 25ML", history) == ("Expenses:Hygiene:Vicks", "")


@pytest.mark.parametrize(
    "name",
    [
        "BRITANNIA TREAT ORANGE WAFERS",  # brand word "Treat" must not pick Expenses:Treat
        "MANI MARK ELLU MITTAI",  # brand word "Mani" must not pick Expenses:Gift:Mani
        "AQUAFINA WATER 2L",  # two Water accounts: ambiguous
        "SOMETHING NEW",
        "500 G",  # no words at all
    ],
)
def test_items_without_a_clear_account_are_uncategorized(history, name):
    assert choose_account(name, history) == (UNCATEGORIZED, "new item")


def test_payee_uses_the_journals_spelling(history):
    assert choose_payee("Corner Grocery", history) == "CORNER GROCERY"  # the most frequent spelling
    assert choose_payee("New Shop Pvt Ltd", history) == "NEW SHOP PVT LTD"


def test_notes():
    assert note_for("PRINGLES SOUR CREAM 107G", "2") == "Pringles sour cream 107g x2"
    assert note_for("Mentos", "1.00") == "Mentos"
    assert note_for("Loose onions", "0.690") == "Loose onions x0.69"
    assert note_for("Note: odd", None) == "Note  odd"  # `word:` would be a ledger metadata tag


# --- drafting -------------------------------------------------------------------------------


def invoice(**overrides):
    fields = dict(
        vendor="Corner Grocery",
        invoice_date="2026-12-23",
        line_items=[
            LineItem(description="LAYS WEST INDIES HOT & SWEET CHILLI 48G", quantity="2", amount="50.00"),
            LineItem(description="VICKS VAPORUB 25ML", amount="109.00"),
            LineItem(description="SOMETHING NEW", amount="10.00"),
        ],
        subtotal=None,
        discounts=[],
        taxes=[],
        fees=[],
        total="169.00",
    )
    fields.update(overrides)
    return make_invoice(**fields)


def test_draft_entry(history):
    inv = invoice(fees=[Charge(label="Delivery fee", amount="10.00")], total="179.00")
    draft = draft_entry(inv, reconcile(inv), history, "Liabilities:CreditCard")
    assert draft.render() == (
        "2026/12/23 * CORNER GROCERY\n"
        "    Expenses:Food:Grocery:Snacks           INR 50.00  ;; Lays west indies hot & sweet chilli 48g x2\n"
        "    Expenses:Hygiene:Vicks                INR 109.00  ;; Vicks vaporub 25ml\n"
        "    Expenses:Uncategorized                 INR 10.00  ;; Something new (new item)\n"
        "    Expenses:Food:Handling                 INR 10.00  ;; Delivery fee\n"
        "    Liabilities:CreditCard"
    )
    assert not draft.payment_suggested and not draft.warnings
    assert [p.amount for p in draft.uncategorized] == [Decimal("10.00")]


def test_round_offs_taxes_and_discounts(history):
    inv = invoice(
        fees=[Charge(label="Round off", amount="-0.10")],
        taxes=[Charge(label="GST", amount="5.00")],
        discounts=[Charge(label="Promo", amount="4.00")],
        total="169.90",  # 169 - 4 + 5 - 0.10
    )
    draft = draft_entry(inv, reconcile(inv), history, "Liabilities:CreditCard")
    extra = [(p.account, p.amount, p.note) for p in draft.postings[3:-1]]
    assert extra == [
        (UNCATEGORIZED, Decimal("5.00"), "Gst (tax)"),
        (UNCATEGORIZED, Decimal("-4.00"), "Promo (discount)"),
        ("Expenses:Food:Grocery", Decimal("-0.10"), "Round off"),
    ]


def test_printed_and_implied_round_offs_that_cancel_add_no_posting(history):
    inv = invoice(fees=[Charge(label="Round off", amount="-0.10")], total="169.00")  # 168.90 rounds to 169
    draft = draft_entry(inv, reconcile(inv), history, "Liabilities:CreditCard")
    assert all(p.note != "Round off" for p in draft.postings)


def test_implied_round_off_is_booked(history):
    inv = invoice(total="169.00", line_items=[LineItem(description="LAYS WEST INDIES", amount="168.82")])
    draft = draft_entry(inv, reconcile(inv), history, "Liabilities:CreditCard")
    assert draft.postings[-2].render().endswith("INR 0.18  ;; Round off")


def test_payment_account_is_suggested_from_the_payees_history(history):
    draft = draft_entry(invoice(), reconcile(invoice()), history)
    assert draft.payment_suggested and draft.postings[-1].account == "Liabilities:CreditCard"
    unknown = draft_entry(invoice(vendor="New Shop"), reconcile(invoice()), history)
    assert unknown.postings[-1].account == "Liabilities:Unknown"


def test_warnings(history):
    inv = invoice(total="280.00", line_items=[LineItem(description="Snacks", amount="270.00")])
    draft = draft_entry(inv, reconcile(inv), history, "Liabilities:CreditCard")
    assert draft.warnings == ["the invoice does not add up; check the amounts before using this entry"]

    dup = invoice(
        invoice_date="2026-10-21", total="280.00", line_items=[LineItem(description="Snacks", amount="280.00")]
    )
    draft = draft_entry(dup, reconcile(dup), history, "Liabilities:CreditCard")
    assert draft.warnings == ["possible duplicate: line 19 2026/10/23 CORNER GROCERY (INR 280.00)"]


def test_undeclared_accounts_are_flagged(history, monkeypatch):
    monkeypatch.setattr(entry, "choose_account", lambda name, history: ("Expenses:Brand:New", ""))
    draft = draft_entry(invoice(), reconcile(invoice()), history, "Liabilities:CreditCard")
    assert "Expenses:Brand:New is not declared" in draft.warnings


def test_invoice_without_a_date(history):
    with pytest.raises(ValueError, match="no date"):
        draft_entry(invoice(invoice_date=None), reconcile(invoice()), history)


def test_insert_json_matches_the_skills_format():
    draft = Draft(
        date(2026, 12, 23),
        "SHOP",
        [Posting("Expenses:Food:Grocery", Decimal("1234.5"), "Big shop"), Posting("Assets:Bank", None)],
    )
    assert draft.to_insert_json() == {
        "date": "2026/12/23",
        "payee": "SHOP",
        "postings": [
            {"account": "Expenses:Food:Grocery", "amount": "1,234.50", "note": "Big shop"},
            {"account": "Assets:Bank"},
        ],
    }


# --- validation with ledger ------------------------------------------------------------------


def test_validation_without_ledger(monkeypatch, history, journal):
    monkeypatch.setattr(entry.shutil, "which", lambda name: None)
    draft = draft_entry(invoice(), reconcile(invoice()), history, "Liabilities:CreditCard")
    assert validate(draft, journal) == ["ledger is not installed; the draft was not validated"]


@pytest.mark.skipif(shutil.which("ledger") is None, reason="needs the ledger CLI")
def test_validation_with_ledger(history, journal):
    draft = draft_entry(invoice(), reconcile(invoice()), history, "Liabilities:CreditCard")
    assert validate(draft, journal) == []
    draft.postings[0].account = "Expenses:Not:Declared"
    assert any("Expenses:Not:Declared" in line for line in validate(draft, journal))


# --- the ledger-ai command ------------------------------------------------------------------


@pytest.fixture
def extracted(monkeypatch):
    """Make extract_invoice return `state.invoice`."""
    state = type("State", (), {"invoice": invoice()})()

    def extract_invoice(path, config):
        return ExtractionResult(invoice=state.invoice, reconciliation=reconcile(state.invoice), attempts=1)

    monkeypatch.setattr(cli, "extract_invoice", extract_invoice)
    return state


def test_cli_entry_needs_a_journal(monkeypatch, capsys):
    monkeypatch.delenv("LEDGER_AI_JOURNAL", raising=False)
    with pytest.raises(SystemExit):
        cli.main(["receipt.jpg", "--entry"])
    assert "--entry needs the journal" in capsys.readouterr().err


def test_cli_prints_the_draft(extracted, journal, capsys, monkeypatch):
    monkeypatch.setattr(cli, "validate", lambda draft, journal: [])
    assert cli.main(["receipt.jpg", "--entry", "--journal", str(journal)]) == 0
    out = capsys.readouterr().out
    assert "Draft ledger entry (not written to the journal)" in out
    assert "2026/12/23 * CORNER GROCERY" in out
    assert "payment account suggested from past CORNER GROCERY entries" in out
    assert "1 item(s) in Expenses:Uncategorized" in out
    assert "ledger --pedantic: OK" in out


def test_cli_reports_warnings_and_validation_failures(extracted, journal, capsys, monkeypatch):
    extracted.invoice = invoice(total="999.00", line_items=[LineItem(description="VICKS VAPORUB", amount="109.00")])
    monkeypatch.setattr(cli, "validate", lambda draft, journal: ["Error: Unknown account"])
    args = ["receipt.jpg", "--entry", "--journal", str(journal), "--payment-account", "Assets:Bank"]
    assert cli.main(args) == 1
    out = capsys.readouterr().out
    assert "warning: the invoice does not add up" in out and "FAILED\n    Error: Unknown account" in out
    assert "suggested" not in out and "Uncategorized" not in out


def test_cli_entry_json(extracted, journal, capsys):
    assert cli.main(["receipt.jpg", "--entry-json", "--journal", str(journal)]) == 0
    [tx] = json.loads(capsys.readouterr().out)
    assert tx["date"] == "2026/12/23" and tx["postings"][-1] == {"account": "Liabilities:CreditCard"}
    extracted.invoice = invoice(total="999.00")
    assert cli.main(["receipt.jpg", "--entry-json", "--journal", str(journal)]) == 1


def test_cli_entry_without_a_date(extracted, journal, capsys):
    extracted.invoice = invoice(invoice_date=None)
    assert cli.main(["receipt.jpg", "--entry", "--journal", str(journal)]) == 2
    assert "cannot draft an entry: the invoice has no date" in capsys.readouterr().err
