from datetime import date
from decimal import Decimal

from ledger_ai.journal import read_journal

JOURNAL = """\
; top-level comment
2026/09/30 * Old entry
    Expenses:Food                          INR 10.00
    Assets:Wallet

2026/10/02 ! (#42) Units
    ; a comment inside the transaction
    Assets:Investments:MF                  12.5 UTINIFTY @@ INR 1,000.00
    Expenses:Fees                          INR 5.00
\x20\x20\x20\x20
    Assets:Bank
account Expenses:Food
    Expenses:Ignored                       INR 99.00
"""


def test_edge_cases(tmp_path):
    path = tmp_path / "j.dat"
    path.write_text(JOURNAL)
    [units] = read_journal(path, since=date(2026, 10, 1))  # the September entry is filtered out
    assert units.payee == "Units"  # state marker and code are stripped
    assert [p.account for p in units.postings] == ["Assets:Investments:MF", "Expenses:Fees", "Assets:Bank"]
    assert units.postings[0].amount is None  # non-INR amounts are kept as raw text only
    assert units.balancing_amount() == Decimal("-5.00")
    # A directive line ends the transaction, so the indented line after it is ignored.
    assert all(p.account != "Expenses:Ignored" for p in units.postings)

    assert len(read_journal(path)) == 2
