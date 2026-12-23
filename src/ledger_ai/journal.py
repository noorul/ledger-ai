"""Minimal reader for ledger-cli journals: transactions, postings and notes.

Handles the subset the journal uses for day-to-day entries:

    2026/10/23 * CORNER GROCERY
        Expenses:Food:Grocery:Fruit           INR 180.10  ;; Apples x20 (bill 21/10)
        Liabilities:CreditCard

Postings with a non-INR amount (mutual fund units etc.) are kept with
`amount=None` and the raw text, and the elided posting stays `amount=None`.
"""

import datetime as dt
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

TXN_RE = re.compile(r"^(\d{4})/(\d{2})/(\d{2})(?:=(\d{4})/(\d{2})/(\d{2}))?\s+(?:[*!]\s+)?(?:\([^)]*\)\s+)?(.*)$")
POSTING_RE = re.compile(r"^\s+([^\s;].*?)(?:\s{2,}|\t)(.*)$")
INR_RE = re.compile(r"^INR\s+(-?[\d,]+(?:\.\d+)?)$")


@dataclass
class Posting:
    account: str
    amount: Decimal | None  # None for the elided balancing posting or non-INR amounts
    note: str
    raw: str


@dataclass
class Transaction:
    line: int  # 1-based line number of the header
    date: dt.date
    aux_date: dt.date | None
    payee: str
    postings: list[Posting] = field(default_factory=list)

    def balancing_amount(self) -> Decimal:
        """What the elided (payment) posting receives: minus the sum of the explicit ones."""
        return -sum((p.amount for p in self.postings if p.amount is not None), Decimal("0"))


def _parse_posting(line: str) -> Posting | None:
    body, _, note = line.partition(";")
    note = note.lstrip(";").strip()
    body = body.rstrip()
    if not body.strip():
        return None
    m = POSTING_RE.match(body)
    if not m:
        return Posting(account=body.strip(), amount=None, note=note, raw=line)
    account, amount_text = m.group(1).strip(), m.group(2).strip()
    am = INR_RE.match(amount_text)
    amount = Decimal(am.group(1).replace(",", "")) if am else None
    return Posting(account=account, amount=amount, note=note, raw=line)


def read_journal(path: str | Path, since: dt.date | None = None) -> list[Transaction]:
    txns: list[Transaction] = []
    current: Transaction | None = None
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            m = TXN_RE.match(line)
            if m:
                y, mo, d, ay, am, ad, payee = m.groups()
                txn_date = dt.date(int(y), int(mo), int(d))
                aux = dt.date(int(ay), int(am), int(ad)) if ay else None
                current = Transaction(line=lineno, date=txn_date, aux_date=aux, payee=payee.strip())
                if since is None or txn_date >= since:
                    txns.append(current)
                continue
            if current is None or not line.startswith((" ", "\t")):
                current = None if line and not line.startswith((" ", "\t", ";")) else current
                continue
            if line.strip().startswith(";"):
                continue
            posting = _parse_posting(line)
            if posting:
                current.postings.append(posting)
    return txns
