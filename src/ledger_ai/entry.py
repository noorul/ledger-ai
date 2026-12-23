"""Draft a ledger entry from a checked invoice, using the journal's own history.

Everything here is deterministic: no model is involved. Each item gets the
account its past postings agree on; items with no history or disagreeing
history go to Expenses:Uncategorized with a note, to be categorised by hand.

The draft follows the journal's conventions (the ledger-add skill's format):
amounts right-aligned, `;; notes`, round-offs booked to Expenses:Food:Grocery
and delivery/handling fees to Expenses:Food:Handling. Nothing is written to
the journal: the draft is shown, validated with `ledger --pedantic` on a
temporary copy of the declarations, and offered as insert.py-style JSON.
"""

import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from ledger_ai.journal import Transaction, read_journal
from ledger_ai.models import Invoice, to_decimal
from ledger_ai.reconcile import Reconciliation

UNCATEGORIZED = "Expenses:Uncategorized"
ROUND_OFF_ACCOUNT = "Expenses:Food:Grocery"
FEES_ACCOUNT = "Expenses:Food:Handling"

# An item matches a past posting when most of its words appear in the note,
# and the account is used when at least this share of those matches agree.
MIN_WORD_OVERLAP = 0.6
MIN_AGREEMENT = 2 / 3
# Matching an item word to an account name only within the parts of the tree a
# shop receipt belongs to: brand words like "Treat" or "Mani" must not pick
# Expenses:Treat or Expenses:Gift:Mani.
NAME_MATCH_PREFIXES = ("Expenses:Food:", "Expenses:Hygiene:", "Expenses:House:")

_SIZE = re.compile(r"\b\d+(\.\d+)?\s*(g|gm|gms|kg|ml|l|ltr|n|pcs|pc)\b")
_COUNT = re.compile(r"\bx\s*\d+\b")
_STOPWORDS = {"and", "the", "of", "with", "rs", "pack", "packet", "flavour", "flavor", "new"}


def words(text: str) -> set[str]:
    """Comparable words of a product name: lower case, no sizes, counts or apostrophes."""
    text = _COUNT.sub(" ", _SIZE.sub(" ", text.lower().replace("'", "").replace("\u2019", "")))
    return {w for w in re.findall(r"[a-z]+", text) if len(w) > 1 and w not in _STOPWORDS}


def money(amount: Decimal) -> str:
    return f"{amount:,.2f}"


@dataclass
class Posting:
    account: str
    amount: Decimal | None  # None for the payment posting, which ledger balances
    note: str = ""
    reason: str = ""  # why the account is uncertain ("new item", "model guess", ...); shown after the note
    item: bool = False  # a line item from the receipt (not a fee, tax, discount or payment)

    @property
    def full_note(self) -> str:
        return f"{self.note} ({self.reason})" if self.reason else self.note

    def render(self) -> str:
        if self.amount is None:
            line = f"    {self.account}"
        else:
            amount = f"INR {money(self.amount)}"
            line = f"    {self.account}{' ' * max(48 - len(self.account) - len(amount), 2)}{amount}"
        return f"{line}  ;; {self.full_note}" if self.full_note else line


@dataclass
class Draft:
    date: date
    payee: str
    postings: list[Posting]
    payment_suggested: bool = False  # the payment account was guessed from history
    warnings: list[str] = field(default_factory=list)

    @property
    def uncategorized(self) -> list[Posting]:
        return [p for p in self.postings if p.account == UNCATEGORIZED]

    def render(self) -> str:
        return "\n".join([f"{self.date:%Y/%m/%d} * {self.payee}", *(p.render() for p in self.postings)])

    def to_insert_json(self) -> dict:
        """The transaction in the format the ledger-add skill's insert.py reads."""
        postings: list[dict] = []
        for p in self.postings:
            entry: dict = {"account": p.account}
            if p.amount is not None:
                entry["amount"] = money(p.amount)
            if p.full_note:
                entry["note"] = p.full_note
            postings.append(entry)
        return {"date": f"{self.date:%Y/%m/%d}", "payee": self.payee, "postings": postings}


# --- what the journal knows ------------------------------------------------------------


@dataclass
class History:
    notes: list[tuple[set[str], str]]  # (words of a posting note, its account)
    payees: Counter[str]
    payments: dict[str, Counter[str]]  # payee -> accounts of the balancing posting
    declared: set[str]
    transactions: list[Transaction]

    @classmethod
    def load(cls, journal: Path) -> "History":
        return cls.from_transactions(read_journal(journal), declared_accounts(journal))

    def before(self, day: date) -> "History":
        """What the journal knew before `day`: for evals, so an entry can't be matched against itself."""
        return History.from_transactions([t for t in self.transactions if t.date < day], self.declared)

    @classmethod
    def from_transactions(cls, txns: list[Transaction], declared: set[str]) -> "History":
        notes: list[tuple[set[str], str]] = []
        payments: dict[str, Counter[str]] = {}
        for t in txns:
            for p in t.postings:
                if p.amount is not None and p.account.startswith("Expenses:") and p.note:
                    notes.append((words(p.note), p.account))
            elided = [p.account for p in t.postings if p.amount is None]
            if elided:
                payments.setdefault(t.payee, Counter()).update(elided)
        return cls(notes, Counter(t.payee for t in txns), payments, declared, txns)


def declared_accounts(journal: Path) -> set[str]:
    """`account` directives in the journal and the files it includes."""
    accounts = set()
    for path in [journal, *included_files(journal)]:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("account "):
                accounts.add(line.split(None, 1)[1].strip())
    return accounts


def included_files(journal: Path) -> list[Path]:
    paths = []
    for line in journal.read_text(encoding="utf-8").splitlines():
        if line.startswith("include "):
            path = journal.parent / line.split(None, 1)[1].strip()
            if path.exists():
                paths.append(path)
    return paths


# --- choosing accounts -------------------------------------------------------------------


def choose_account(name: str, history: History) -> tuple[str, str]:
    """(account, reason) for an item; reason is empty when the choice is confident."""
    item = words(name)
    if item:
        needed = min(2, len(item))
        counts = Counter(
            account
            for note, account in history.notes
            if len(item & note) >= needed and len(item & note) / len(item) >= MIN_WORD_OVERLAP
        )
        if counts:
            (top, n), total = counts.most_common(1)[0], sum(counts.values())
            if n / total >= MIN_AGREEMENT:
                return top, ""
            options = " / ".join(f"{a.rsplit(':', 1)[-1]} {c}" for a, c in counts.most_common(3))
            return UNCATEGORIZED, f"past accounts disagree, {options}"
        # No history: the item may name an account directly (Vicks -> Expenses:Hygiene:Vicks).
        pairs = {a + b for a, b in zip(sorted(item), sorted(item)[1:], strict=False)}
        leaves = [
            a
            for a in history.declared
            if a.startswith(NAME_MATCH_PREFIXES)
            and len(leaf := a.rsplit(":", 1)[-1].lower()) >= 3
            and leaf in item | pairs
        ]
        if len(leaves) == 1:
            return leaves[0], ""
    return UNCATEGORIZED, "new item"


def choose_payee(vendor: str, history: History) -> str:
    """The journal's own spelling of this merchant, else the vendor as printed."""
    vendor_words = words(vendor)
    known = [(n, p) for p, n in history.payees.items() if vendor_words and vendor_words <= words(p)]
    return max(known)[1] if known else vendor.upper()


def note_for(description: str, quantity: str | None) -> str:
    note = description.strip().capitalize()
    if quantity and to_decimal(quantity) not in (Decimal(0), Decimal(1)):
        note += f" x{to_decimal(quantity).normalize():f}"
    return note.replace(":", " ")  # `word:` in a comment is a metadata tag to ledger


# --- the draft ----------------------------------------------------------------------------


def draft_entry(invoice: Invoice, rec: Reconciliation, history: History, payment_account: str | None = None) -> Draft:
    if invoice.invoice_date is None:
        raise ValueError("the invoice has no date; enter it by hand")
    day = date.fromisoformat(invoice.invoice_date)
    payee = choose_payee(invoice.vendor, history)
    postings = []
    for item in invoice.line_items:
        account, reason = choose_account(item.description, history)
        note = note_for(item.description, item.quantity)
        postings.append(Posting(account, to_decimal(item.amount), note, reason=reason, item=True))

    round_off = rec.round_off
    for fee in invoice.fees:
        if "round" in fee.label.lower():
            round_off += to_decimal(fee.amount)
        else:
            postings.append(Posting(FEES_ACCOUNT, to_decimal(fee.amount), note_for(fee.label, None)))
    for tax in invoice.taxes:
        postings.append(Posting(UNCATEGORIZED, to_decimal(tax.amount), f"{note_for(tax.label, None)} (tax)"))
    for discount in invoice.discounts:
        postings.append(
            Posting(UNCATEGORIZED, -abs(to_decimal(discount.amount)), f"{note_for(discount.label, None)} (discount)")
        )
    if round_off:
        postings.append(Posting(ROUND_OFF_ACCOUNT, round_off, "Round off"))

    warnings = []
    if not rec.ok:
        warnings.append("the invoice does not add up; check the amounts before using this entry")
    paid = sum((p.amount for p in postings if p.amount is not None), Decimal(0))
    suggested = payment_account is None
    if payment_account is None:
        past = history.payments.get(payee, Counter())
        payment_account = past.most_common(1)[0][0] if past else "Liabilities:Unknown"
    postings.append(Posting(payment_account, None))
    warnings += duplicates(day, paid, history)
    for p in postings:
        if p.amount is not None and p.account not in history.declared:
            warnings.append(f"{p.account} is not declared")
    return Draft(day, payee, postings, payment_suggested=suggested, warnings=warnings)


def duplicates(day: date, amount: Decimal, history: History) -> list[str]:
    """Entries with the same total soon after the bill: a statement line may already record it."""
    return [
        f"possible duplicate: line {t.line} {t.date:%Y/%m/%d} {t.payee} (INR {money(amount)})"
        for t in history.transactions
        if day - timedelta(days=3) <= t.date <= day + timedelta(days=45)
        and abs(abs(t.balancing_amount()) - amount) <= Decimal("0.01")
    ]


def validate(draft: Draft, journal: Path) -> list[str]:
    """Problems `ledger --pedantic` finds in the draft, checked against the journal's declarations."""
    ledger = shutil.which("ledger")
    if ledger is None:
        return ["ledger is not installed; the draft was not validated"]
    includes = "".join(f"include {path}\n" for path in included_files(journal))
    with tempfile.NamedTemporaryFile("w", suffix=".dat", encoding="utf-8") as tmp:
        tmp.write(f"{includes}\n{draft.render()}\n")
        tmp.flush()
        result = subprocess.run([ledger, "--pedantic", "-f", tmp.name, "bal"], capture_output=True, text=True)
    return [] if result.returncode == 0 else [line for line in result.stderr.splitlines() if line.strip()]
