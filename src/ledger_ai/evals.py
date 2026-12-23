"""Evaluate invoice extraction against entries already in the ledger journal.

Gold data comes from the journal: each case pairs a receipt file with the
journal transaction it was entered as, and the subset of that transaction's
postings that came from the receipt (entries sometimes add things that aren't
on the bill). The expected values are snapshotted into the case file so later
journal edits don't silently change the gold.

    ledger-ai-eval propose FILE...      extract, find the matching journal entry, write proposed cases
    ledger-ai-eval run                  score a backend on the confirmed cases
    ledger-ai-eval compare RUN RUN      side-by-side of two saved runs

Cases live in evals/data/cases.jsonl with "status": "proposed" | "confirmed" |
"skip". Review proposals and flip them to "confirmed" (editing "include" if
the proposal picked the wrong postings) before trusting the numbers.

Each case also has a "split": "dev" cases are the ones you look at while
improving prompts and code; "test" cases are held out and only scored, to
check that improvements carry over to receipts nobody tuned against. Cases
without a split count as "dev".
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from ledger_ai.classify import MODEL_GUESS
from ledger_ai.cli import add_backend_args, classify_with_backend, config_from_args
from ledger_ai.entry import UNCATEGORIZED, History, draft_entry
from ledger_ai.extract import BackendConfig, extract_invoice_async
from ledger_ai.journal import Transaction, read_journal
from ledger_ai.models import Invoice, to_decimal
from ledger_ai.reconcile import Reconciliation

DEFAULT_DATA_DIR = os.environ.get("LEDGER_AI_EVAL_DIR", "evals/data")
CENT = Decimal("0.01")
# A receipt's date is right if it falls this many days before/after its journal
# entry: entries are dated when posted or paid, often a day or two after the bill.
DATE_DAYS_BEFORE, DATE_DAYS_AFTER = 10, 1
MIN_ITEM_MATCH = 0.5  # share of extracted line items that must appear in a journal entry
WHATSAPP_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


# --- gold ---------------------------------------------------------------------


def is_round_off(note: str) -> bool:
    return "round off" in note.lower() or "round-off" in note.lower()


def is_fee(account: str, note: str) -> bool:
    return ":Handling" in account or bool(
        re.search(r"\b(delivery|handling|packaging|platform) (fee|charge)", note.lower())
    )


def expected_from_postings(txn: Transaction, include: list[int]) -> dict:
    """Bucket the receipt's postings. Only `items` and `total` are scored."""
    buckets: dict[str, list] = {"items": [], "fees": [], "discounts": [], "adjustments": []}
    total = Decimal("0")
    for i in include:
        p = txn.postings[i]
        if p.amount is None:
            raise ValueError(f"posting {i} of line {txn.line} ({p.account}) has no INR amount; remove it from include")
        total += p.amount
        entry = {"amount": str(p.amount), "account": p.account, "note": p.note}
        if is_fee(p.account, p.note):
            buckets["fees"].append(entry)
        elif is_round_off(p.note):
            buckets["adjustments"].append(entry)
        elif p.amount < 0:
            buckets["discounts"].append(entry)
        else:
            buckets["items"].append(entry)
    return {"total": str(total), **buckets}


# --- scoring -------------------------------------------------------------------


def match_amounts(predicted: list[Decimal], expected: list[Decimal]) -> tuple[int, list[Decimal], list[Decimal]]:
    """Multiset match within a cent. Returns (matched, unmatched predicted, unmatched expected)."""
    remaining = list(expected)
    extra = []
    for amount in predicted:
        hit = next((e for e in remaining if abs(e - amount) <= CENT), None)
        if hit is None:
            extra.append(amount)
        else:
            remaining.remove(hit)
    return len(predicted) - len(extra), extra, remaining


@dataclass
class CaseScore:
    id: str
    ok: bool  # extraction produced an invoice
    total_ok: bool = False
    items_tp: int = 0
    items_fp: int = 0
    items_fn: int = 0
    reconciled: bool = False
    date_ok: bool = False  # extracted invoice date is plausible for the journal entry
    # Accounts of the drafted entry vs the journal, per item whose amount matched:
    acct_history_ok: int = 0  # chosen from history, and right
    acct_history_wrong: int = 0
    acct_model_ok: int = 0  # chosen by the model (--classify), and right
    acct_model_wrong: int = 0
    acct_uncategorized: int = 0
    seconds: float = 0.0
    error: str | None = None
    detail: str = ""

    @property
    def exact(self) -> bool:
        return self.ok and self.total_ok and self.items_fp == 0 and self.items_fn == 0


def date_matches(invoice_date: str | None, journal_date: str) -> bool:
    if not invoice_date:
        return False
    days = (date.fromisoformat(journal_date) - date.fromisoformat(invoice_date)).days
    return -DATE_DAYS_AFTER <= days <= DATE_DAYS_BEFORE


def score_case(case: dict, invoice: Invoice, reconciled: bool, seconds: float) -> CaseScore:
    exp = case["expected"]
    exp_total = Decimal(exp["total"])
    got_total = to_decimal(invoice.total)
    exp_items = [Decimal(i["amount"]) for i in exp["items"]]
    got_items = [to_decimal(li.amount) for li in invoice.line_items]
    if case.get("score_items", True):
        tp, extra, missing = match_amounts(got_items, exp_items)
    else:  # item amounts in the journal were derived (e.g. discount spread by MRP), not printed
        tp, extra, missing = 0, [], []

    detail = []
    if abs(got_total - exp_total) > CENT:
        detail.append(f"total {got_total} != {exp_total}")
    if extra:
        detail.append("extra items " + ", ".join(map(str, extra)))
    if missing:
        notes = {Decimal(i["amount"]): i["note"] for i in exp["items"]}
        detail.append("missing items " + ", ".join(f"{m} ({notes.get(m, '')})" for m in missing))
    date_ok = date_matches(invoice.invoice_date, case["date"])
    if not date_ok:
        detail.append(f"date {invoice.invoice_date or 'missing'} (journal {case['date']})")
    return CaseScore(
        id=case["id"],
        ok=True,
        total_ok=abs(got_total - exp_total) <= CENT,
        items_tp=tp,
        items_fp=len(extra),
        items_fn=len(missing),
        reconciled=reconciled,
        date_ok=date_ok,
        seconds=round(seconds, 1),
        detail="; ".join(detail),
    )


ACCOUNT_FIELDS = ("acct_history_ok", "acct_history_wrong", "acct_model_ok", "acct_model_wrong", "acct_uncategorized")


def short(account: str | None) -> str:
    return (account or "?").rsplit(":", 1)[-1]


async def score_accounts(
    case: dict, invoice: Invoice, rec: Reconciliation, history: History, config: BackendConfig, use_model: bool
) -> tuple[dict[str, int], list[str]]:
    """Draft the entry as it would have been drafted then, and compare its accounts with the journal's.

    The history stops before the case's journal entry, so the entry can't be
    matched against itself (data leakage). Items are paired with the journal's
    postings by amount; items whose amount was misread aren't scored here.
    """
    known = history.before(date.fromisoformat(case["date"]))
    if invoice.invoice_date is None:
        invoice = invoice.model_copy(update={"invoice_date": case["date"]})
    draft = draft_entry(invoice, rec, known, "Liabilities:Unknown")
    if use_model:
        await classify_with_backend(draft, known, config)
    gold = [(Decimal(i["amount"]), i.get("account")) for i in case["expected"]["items"]]
    counts = dict.fromkeys(ACCOUNT_FIELDS, 0)
    wrong = []
    for posting in draft.postings:
        amount = posting.amount
        if not posting.item or amount is None:
            continue
        hit = next((g for g in gold if abs(g[0] - amount) <= CENT), None)
        if hit is None:
            continue
        gold.remove(hit)
        if posting.account == UNCATEGORIZED:
            counts["acct_uncategorized"] += 1
            continue
        source = "model" if posting.reason == MODEL_GUESS else "history"
        right = posting.account == hit[1]
        counts[f"acct_{source}_{'ok' if right else 'wrong'}"] += 1
        if not right:
            wrong.append(f"{posting.note[:28]} {short(posting.account)} (journal {short(hit[1])}, {source})")
    return counts, wrong


def summarize(scores: list[CaseScore]) -> dict:
    n = len(scores)
    tp = sum(s.items_tp for s in scores)
    fp = sum(s.items_fp for s in scores)
    fn = sum(s.items_fn for s in scores)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "cases": n,
        "errors": sum(not s.ok for s in scores),
        "exact": sum(s.exact for s in scores),
        "total_ok": sum(s.total_ok for s in scores),
        "reconciled": sum(s.reconciled for s in scores),
        "date_ok": sum(s.date_ok for s in scores),
        **{key: sum(getattr(s, key) for s in scores) for key in ACCOUNT_FIELDS},
        "item_precision": round(precision, 3),
        "item_recall": round(recall, 3),
        "item_f1": round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0,
        "median_seconds": sorted(s.seconds for s in scores)[n // 2] if n else 0,
    }


# --- storage -----------------------------------------------------------------


def load_cases(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save_cases(path: Path, cases: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))


def case_id(file: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "-", file.stem.lower()).strip("-")


# --- propose -----------------------------------------------------------------


def file_date(path: Path) -> date:
    m = WHATSAPP_DATE_RE.search(path.name)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime).date()


def invoice_amounts(invoice: Invoice) -> list[Decimal]:
    amounts = [to_decimal(li.amount) for li in invoice.line_items]
    for charge in (*invoice.discounts, *invoice.fees, *invoice.taxes):
        amounts.append(to_decimal(charge.amount))
    return amounts


def payee_overlap(vendor: str, payee: str) -> float:
    def words(text: str) -> set[str]:
        return set(re.findall(r"[a-z]{3,}", text.lower()))

    a, b = words(vendor), words(payee)
    return len(a & b) / len(a) if a else 0.0


def best_match(
    invoice: Invoice, anchor: date, txns: list[Transaction], taken: set[int], window_days: tuple[int, int] = (5, 60)
):
    """Find the journal entry for an invoice.

    Returns (txn, score, include, by_items). Entries are matched on line-item
    amounts; failing that, on the invoice total plus payee/date, for entries
    whose item amounts were derived rather than copied (e.g. a total discount
    spread across items).
    """
    items = [to_decimal(li.amount) for li in invoice.line_items]
    total = to_decimal(invoice.total)
    before, after = window_days  # days before / after the anchor date to search
    window = [
        t
        for t in txns
        if t.line not in taken and anchor - timedelta(days=before) <= t.date <= anchor + timedelta(days=after)
    ]

    best = None
    for txn in window:
        posted = [p.amount for p in txn.postings if p.amount is not None]
        matched, _, _ = match_amounts(items, posted)
        if not items or matched / len(items) < MIN_ITEM_MATCH:
            continue
        score = (
            matched / len(items) + 0.3 * payee_overlap(invoice.vendor, txn.payee) - abs((txn.date - anchor).days) / 365
        )
        if best is None or score > best[0]:
            best = (score, txn)
    if best is not None:
        score, txn = best
        # Include postings whose amount (either sign) matches something on the invoice.
        pool = invoice_amounts(invoice)
        include = []
        for i, p in enumerate(txn.postings):
            if p.amount is None:
                continue
            hit = next((a for a in pool if abs(abs(a) - abs(p.amount)) <= CENT), None)
            if hit is not None:
                pool.remove(hit)
                include.append(i)
        return txn, round(score, 2), include, True

    for txn in sorted(window, key=lambda t: abs((t.date - anchor).days)):
        expenses = {
            i: p.amount
            for i, p in enumerate(txn.postings)
            if p.amount is not None and p.account.startswith("Expenses:")
        }
        if (
            expenses
            and abs(sum(expenses.values(), Decimal("0")) - total) <= CENT
            and (payee_overlap(invoice.vendor, txn.payee) > 0 or abs((txn.date - anchor).days) <= 2)
        ):
            return txn, 0.5, list(expenses), False
    return None, 0.0, [], False


async def propose(
    files: list[Path], config: BackendConfig, journal: Path, cases_path: Path, concurrency: int, split: str = "test"
) -> None:
    cases = load_cases(cases_path)
    known = {c["id"] for c in cases}
    taken = {c["journal_line"] for c in cases if c.get("status") != "skip"}
    # Files are often downloaded long after the bill, so look well back.
    txns = read_journal(journal, since=min(file_date(f) for f in files) - timedelta(days=120))
    sem = asyncio.Semaphore(concurrency)

    async def extract(f: Path):
        async with sem:
            try:
                return f, await extract_invoice_async(f, config), None
            except Exception as e:
                return f, None, e

    todo = [f for f in files if case_id(f) not in known]
    for f in files:
        if case_id(f) in known:
            print(f"skip (already a case): {f.name}")
    results = await asyncio.gather(*(extract(f) for f in todo))

    for f, result, error in results:
        if error:
            print(f"\n✗ {f.name}: extraction failed: {error}")
            continue
        inv = result.invoice
        if inv.invoice_date:
            # Journal entries are posted on the bill date or later (statements lag).
            anchor, window = date.fromisoformat(inv.invoice_date), (5, 60)
        else:
            # Files are saved after the bill, sometimes weeks later: look back.
            anchor, window = file_date(f), (120, 5)
        txn, score, include, by_items = best_match(inv, anchor, txns, taken, window)
        print(
            f"\n{f.name}\n  extracted: {inv.vendor} {inv.invoice_date} total {inv.total} ({len(inv.line_items)} items)"
        )
        if txn is None:
            print("  no matching journal entry found")
            continue
        taken.add(txn.line)
        how = "items" if by_items else "total only; item amounts not scored"
        print(f"  match ({how}, score {score}): line {txn.line}  {txn.date} {txn.payee}")
        for i, p in enumerate(txn.postings):
            mark = "+" if i in include else " "
            print(f"   {mark} [{i}] {p.account:<40} {p.amount or ''!s:>10}  {p.note}")
        cases.append(
            {
                "id": case_id(f),
                "file": str(f),
                "status": "proposed",
                "journal_line": txn.line,
                "date": txn.date.isoformat(),
                "payee": txn.payee,
                "include": include,
                "expected": expected_from_postings(txn, include),
                "match_score": score,
                "score_items": by_items,
                "split": split,
                "comment": "",
            }
        )
    save_cases(cases_path, cases)
    print(
        f"\nwrote {cases_path}; review proposals and set status to 'confirmed' "
        "(fix 'include' where needed, then run `refresh`)"
    )


def refresh(journal: Path, cases_path: Path) -> None:
    """Re-snapshot expected values from the journal after editing a case's journal_line/include."""
    cases = load_cases(cases_path)
    txns = {t.line: t for t in read_journal(journal)}
    for c in cases:
        txn = txns.get(c["journal_line"])
        if txn is None or txn.date.isoformat() != c["date"] or txn.payee != c["payee"]:
            print(
                f"! {c['id']}: journal line {c['journal_line']} no longer is {c['date']} {c['payee']}; fix journal_line"
            )
            continue
        c["expected"] = expected_from_postings(txn, c["include"])
    save_cases(cases_path, cases)


# --- run / compare -------------------------------------------------------------


async def run(
    config: BackendConfig,
    cases_path: Path,
    runs_dir: Path,
    statuses: set[str],
    concurrency: int,
    only: str | None,
    split: str | None = None,
    journal: Path | None = None,
    use_model: bool = False,
) -> Path:
    cases = [
        c
        for c in load_cases(cases_path)
        if c.get("status") in statuses
        and (not only or re.search(only, c["id"]))
        and (split is None or c.get("split", "dev") == split)
    ]
    if not cases:
        sys.exit(f"no cases with status {sorted(statuses)} and split {split or 'any'} in {cases_path}")
    sem = asyncio.Semaphore(concurrency)
    history = await asyncio.to_thread(History.load, journal) if journal else None

    done = 0

    def progress(score: CaseScore, usage: dict | None) -> None:
        nonlocal done
        done += 1
        tokens = f"  {usage['completion_tokens']} tok" if usage else ""
        info = score.error if not score.ok else score.detail
        print(
            f"[{done}/{len(cases)}] {mark(score):<6} {score.seconds:>6.1f}s{tokens}  {score.id[:44]}  {info or ''}",
            flush=True,
        )

    async def one(case: dict):
        async with sem:
            print(f"  start {case['id'][:44]}", flush=True)
            start = time.monotonic()
            try:
                result = await extract_invoice_async(case["file"], config)
                score = score_case(case, result.invoice, result.reconciliation.ok, time.monotonic() - start)
            except Exception as e:
                # One bad case must not lose the rest of the run. A failure misses every expected item.
                missed = len(case["expected"]["items"]) if case.get("score_items", True) else 0
                score = CaseScore(
                    id=case["id"], ok=False, items_fn=missed, seconds=round(time.monotonic() - start, 1), error=str(e)
                )
                progress(score, None)
                return score, None
            if history is not None:
                try:
                    counts, wrong = await score_accounts(
                        case, result.invoice, result.reconciliation, history, config, use_model
                    )
                except ValueError as e:  # no entry could be drafted
                    wrong = [f"no entry drafted ({e})"]
                else:
                    for key, value in counts.items():
                        setattr(score, key, value)
                if wrong:
                    score.detail = "; ".join(filter(None, [score.detail, "accounts " + ", ".join(wrong)]))
            progress(score, result.usage)
            return score, {**result.invoice.model_dump(), "_attempts": result.attempts, "_usage": result.usage}

    outcomes = await asyncio.gather(*(one(c) for c in cases))
    scores = [s for s, _ in outcomes]
    label = config.name if config.name == "acp" else f"openai-{(config.model or 'default').replace('/', '_')}"
    if config.name == "openai" and config.text_hint:
        label += f"+text-{config.ocr}"
    if config.name == "openai" and not config.thinking:
        label += "+nothink"
    if use_model:
        label += "+classify"
    now = datetime.now()
    out = runs_dir / f"{now:%Y%m%d-%H%M%S}-{label}{'-' + split if split else ''}.json"
    report = {
        "backend": label,
        "split": split or "all",
        "created": now.isoformat(timespec="seconds"),
        "summary": summarize(scores),
        "cases": [{**asdict(s), "exact": s.exact, "extracted": inv} for s, inv in outcomes],
    }
    # File I/O runs in a worker thread so it doesn't block the event loop.
    await asyncio.to_thread(write_json, out, report)
    print_run(label, scores)
    print(f"\nsaved {out}")
    return out


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def mark(score: CaseScore) -> str:
    if not score.ok:
        return "ERROR"
    return "exact" if score.exact else ("total" if score.total_ok else "wrong")


def print_run(label: str, scores: list[CaseScore]) -> None:
    print(f"\n{label}")
    for s in scores:
        info = s.error if not s.ok else s.detail
        print(f"  {mark(s):<6} {s.seconds:>6.1f}s  {s.id[:44]:<44} {info or ''}")
    sm = summarize(scores)
    n = sm["cases"]
    print(
        f"\n  exact {sm['exact']}/{n}   total ok {sm['total_ok']}/{n}   date ok {sm['date_ok']}/{n}   "
        f"errors {sm['errors']}   "
        f"items P {sm['item_precision']:.2f} R {sm['item_recall']:.2f} F1 {sm['item_f1']:.2f}   "
        f"self-reconciled {sm['reconciled']}/{n}   median {sm['median_seconds']}s"
    )
    hist = sm["acct_history_ok"] + sm["acct_history_wrong"]
    model = sm["acct_model_ok"] + sm["acct_model_wrong"]
    if hist + model + sm["acct_uncategorized"]:
        print(
            f"  accounts   from history {sm['acct_history_ok']}/{hist} right   "
            f"by model {sm['acct_model_ok']}/{model} right   uncategorized {sm['acct_uncategorized']}"
        )


def compare(paths: list[Path]) -> None:
    runs = [json.loads(p.read_text()) for p in paths]
    ids = sorted({c["id"] for r in runs for c in r["cases"]})
    by = [{c["id"]: c for c in r["cases"]} for r in runs]
    header = "".join(f"{r['backend'][:18]:<20}" for r in runs)
    print(f"{'case':<44} {header}")
    for cid in ids:
        cells = []
        for b in by:
            c = b.get(cid)
            if c is None:
                cells.append(f"{'-':<20}")
            else:
                status = (
                    "ERROR" if not c["ok"] else ("exact" if c["exact"] else ("total" if c["total_ok"] else "wrong"))
                )
                cells.append(f"{status + ' ' + str(c['seconds']) + 's':<20}")
        print(f"{cid[:44]:<44} {''.join(cells)}")
    print()
    for r in runs:
        print(f"{r['backend']}: {r['summary']}")


# --- CLI -----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ledger-ai-eval", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--journal",
        default=os.environ.get("LEDGER_AI_JOURNAL"),
        help="ledger journal holding the gold entries (or set LEDGER_AI_JOURNAL); needed by propose and refresh",
    )
    parser.add_argument(
        "--data-dir", default=DEFAULT_DATA_DIR, help="cases.jsonl and runs/ live here (default: evals/data)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("propose", help="extract receipts and propose matching journal entries as cases")
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("-j", "--concurrency", type=int, default=3)
    p.add_argument("--split", choices=["dev", "test"], default="test", help="split for new cases (default: test)")
    add_backend_args(p)

    sub.add_parser("refresh", help="re-snapshot expected values from the journal (after editing include/journal_line)")

    r = sub.add_parser("run", help="score a backend on the cases")
    r.add_argument("--include-proposed", action="store_true", help="also score unreviewed proposals")
    r.add_argument("--only", help="regex on case id")
    r.add_argument("--split", choices=["dev", "test"], help="score only this split (default: all cases)")
    r.add_argument(
        "--accounts", action="store_true", help="also draft entries and score their accounts (needs --journal)"
    )
    r.add_argument("--classify", action="store_true", help="with --accounts, let the model categorise new items")
    r.add_argument("-j", "--concurrency", type=int, default=3)
    add_backend_args(r)

    c = sub.add_parser("compare", help="compare saved runs")
    c.add_argument("runs", nargs="+", type=Path)

    args = parser.parse_args(argv)
    if args.command == "run" and args.classify and not (args.accounts and args.backend == "openai"):
        parser.error("--classify needs --accounts and the openai backend")
    data = Path(args.data_dir)
    cases_path = data / "cases.jsonl"

    def journal() -> Path:
        if not args.journal:
            parser.error("the journal is required: pass --journal or set LEDGER_AI_JOURNAL")
        return Path(args.journal).expanduser()

    if args.command == "propose":
        files = [f.expanduser().resolve() for f in args.files]
        asyncio.run(propose(files, config_from_args(args), journal(), cases_path, args.concurrency, args.split))
    elif args.command == "refresh":
        refresh(journal(), cases_path)
    elif args.command == "run":
        statuses = {"confirmed", "proposed"} if args.include_proposed else {"confirmed"}
        asyncio.run(
            run(
                config_from_args(args),
                cases_path,
                data / "runs",
                statuses,
                args.concurrency,
                args.only,
                args.split,
                journal() if args.accounts else None,
                args.classify,
            )
        )
    elif args.command == "compare":  # pragma: no branch (argparse only accepts the commands above)
        compare(args.runs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
