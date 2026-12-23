"""The eval tool end to end: matching, propose, refresh, run, compare and the CLI.

Extraction is replaced by a fake returning canned invoices, and the journal is
a small made-up one, so no model or personal data is involved.
"""

import asyncio
import json
import os
from datetime import date

import pytest
from conftest import make_invoice

from ledger_ai import evals
from ledger_ai.evals import (
    CaseScore,
    best_match,
    compare,
    file_date,
    load_cases,
    mark,
    payee_overlap,
    propose,
    refresh,
    save_cases,
    score_case,
    summarize,
)
from ledger_ai.extract import BackendConfig, ExtractionResult
from ledger_ai.journal import read_journal
from ledger_ai.models import LineItem
from ledger_ai.reconcile import reconcile

# make_invoice(): items 20.00 + 5.50, discount 2.50, tax 1.84, fee 4.00, total 28.84, dated 2026-10-21.
JOURNAL = """\
2026/10/22 * ACME STORES
    Expenses:Food:Widget                   INR 20.00  ;; Widget x2
    Expenses:Food:Gadget                    INR 5.50  ;; Gadget
    Expenses:Food:Handling                  INR 4.00
    Expenses:Food:Other                     INR 7.00  ;; not on the bill
    Liabilities:Card

2026/10/23 * Someone Else
    Expenses:Food:Widget                   INR 20.00
    Liabilities:Card

2026/10/25 * Pharmacy Ltd
    Expenses:Medical                       INR 18.00
    Expenses:Medical                       INR 10.84
    Liabilities:Card

2026/10/26 * Transfer
    Assets:Savings                         INR 28.84
    Liabilities:Card

2026/10/27 * Unrelated Name
    Expenses:Misc                          INR 12.00
    Liabilities:Card
"""


@pytest.fixture
def journal(tmp_path):
    path = tmp_path / "accounts.dat"
    path.write_text(JOURNAL)
    return path


@pytest.fixture
def txns(journal):
    return read_journal(journal)


ANCHOR = date(2026, 10, 21)


# --- matching ---------------------------------------------------------------------


def test_best_match_prefers_the_entry_with_most_matching_items(txns):
    txn, score, include, by_items = best_match(make_invoice(), ANCHOR, txns, taken=set())
    assert txn.payee == "ACME STORES" and by_items
    # Items, plus the 4.00 fee; the 7.00 posting isn't on the invoice and the payment side has no amount.
    assert include == [0, 1, 2]
    assert score > 1


def test_taken_entries_are_skipped(txns):
    txn, _, _, _ = best_match(make_invoice(), ANCHOR, txns, taken={txns[0].line})
    assert txn.payee == "Someone Else"


def test_total_only_match_by_payee(txns):
    invoice = make_invoice(vendor="Pharmacy", line_items=[LineItem(description="Pills", amount="11.11")])
    txn, score, include, by_items = best_match(invoice, ANCHOR, txns, taken=set())
    assert txn.payee == "Pharmacy Ltd" and not by_items and score == 0.5 and include == [0, 1]


def test_total_only_match_by_close_date(txns):
    invoice = make_invoice(vendor="Corner Shop", line_items=[], total="12.00")
    txn, _, _, by_items = best_match(invoice, date(2026, 10, 26), txns, taken=set())
    assert txn.payee == "Unrelated Name" and not by_items


def test_no_match(txns):
    invoice = make_invoice(vendor="Nobody", line_items=[LineItem(description="x", amount="1.23")], total="1.23")
    assert best_match(invoice, ANCHOR, txns, taken=set()) == (None, 0.0, [], False)


def test_payee_overlap():
    assert payee_overlap("Acme Stores", "ACME STORES DOWNTOWN") == 1.0
    assert payee_overlap("A1", "Acme") == 0.0  # no words of 3+ letters to compare


def test_file_date_from_name_or_mtime(tmp_path):
    whatsapp = tmp_path / "WhatsApp Image 2026-01-15 at 09.30.00 AM.jpeg"
    bad = tmp_path / "scan 2026-13-45.pdf"
    plain = tmp_path / "invoice.pdf"
    for f in (whatsapp, bad, plain):
        f.write_text("x")
        os.utime(f, (1_790_000_000, 1_790_000_000))  # 2026-09-21
    assert file_date(whatsapp) == date(2026, 1, 15)
    assert file_date(bad) == file_date(plain) == date.fromtimestamp(1_790_000_000)


# --- scoring -----------------------------------------------------------------------


def case(**overrides):
    base = {
        "id": "c1",
        "file": "c1.pdf",
        "status": "confirmed",
        "date": "2026-10-22",  # journal entry date; make_invoice() is dated the day before
        "expected": {
            "total": "28.84",
            "items": [{"amount": "20.00", "note": "Widget"}, {"amount": "5.50", "note": "Gadget"}],
        },
    }
    base.update(overrides)
    return base


def test_score_reports_total_extra_and_missing():
    invoice = make_invoice(
        total="30.00",
        line_items=[LineItem(description="Widget", amount="20.00"), LineItem(description="?", amount="1.00")],
    )
    s = score_case(case(), invoice, reconciled=False, seconds=2.04)
    assert not s.total_ok and (s.items_tp, s.items_fp, s.items_fn) == (1, 1, 1)
    assert s.detail == "total 30.00 != 28.84; extra items 1.00; missing items 5.50 (Gadget)"
    assert s.seconds == 2.0 and mark(s) == "wrong"


def test_items_not_scored_when_derived():
    s = score_case(case(score_items=False), make_invoice(line_items=[]), reconciled=True, seconds=1)
    assert s.exact and mark(s) == "exact"


def test_marks_and_summary():
    exact = CaseScore(id="a", ok=True, total_ok=True, items_tp=2, reconciled=True, seconds=1.0)
    total = CaseScore(id="b", ok=True, total_ok=True, items_tp=1, items_fp=1, seconds=3.0)
    error = CaseScore(id="c", ok=False, items_fn=1, seconds=2.0, error="boom")
    assert [mark(s) for s in (exact, total, error)] == ["exact", "total", "ERROR"]
    sm = summarize([exact, total, error])
    assert sm["cases"] == 3 and sm["exact"] == 1 and sm["errors"] == 1 and sm["reconciled"] == 1
    assert sm["item_precision"] == 0.75 and sm["item_recall"] == 0.75 and sm["item_f1"] == 0.75
    assert sm["median_seconds"] == 2.0


def test_empty_summary():
    sm = summarize([])
    assert sm["item_precision"] == sm["item_recall"] == sm["item_f1"] == 0.0 and sm["median_seconds"] == 0


def test_cases_file_round_trip(tmp_path):
    path = tmp_path / "data" / "cases.jsonl"
    assert load_cases(path) == []
    save_cases(path, [case(), case(id="c2")])
    path.write_text(path.read_text() + "\n")  # blank lines are ignored
    assert [c["id"] for c in load_cases(path)] == ["c1", "c2"]


# --- propose / refresh --------------------------------------------------------------


def fake_extract(monkeypatch, outcomes: dict):
    """outcomes: file name -> Invoice, or an Exception to raise."""

    async def extract_invoice_async(path, config=None):
        outcome = outcomes[path.name if hasattr(path, "name") else os.path.basename(path)]
        if isinstance(outcome, Exception):
            raise outcome
        return ExtractionResult(invoice=outcome, reconciliation=reconcile(outcome), attempts=1, usage=None)

    monkeypatch.setattr(evals, "extract_invoice_async", extract_invoice_async)


def test_propose(monkeypatch, tmp_path, journal, capsys):
    files = {
        "acme.pdf": make_invoice(),
        "pharmacy.pdf": make_invoice(
            vendor="Pharmacy", invoice_date="25/10/2026", line_items=[LineItem(description="x", amount="9.99")]
        ),
        "nomatch.pdf": make_invoice(
            vendor="Nobody", invoice_date=None, line_items=[LineItem(description="x", amount="1.23")], total="1.23"
        ),
        "broken.pdf": RuntimeError("model fell over"),
        "known.pdf": make_invoice(),
    }
    paths = []
    for name in files:
        p = tmp_path / name
        p.write_text("x")
        os.utime(p, (1_792_540_800, 1_792_540_800))  # 2026-10-20
        paths.append(p)
    fake_extract(monkeypatch, files)
    cases_path = tmp_path / "cases.jsonl"
    save_cases(cases_path, [{"id": "known", "journal_line": 999, "status": "skip"}])

    asyncio.run(propose(paths, BackendConfig(), journal, cases_path, concurrency=2))

    out = capsys.readouterr().out
    assert "skip (already a case): known.pdf" in out
    assert "broken.pdf: extraction failed: model fell over" in out
    assert "no matching journal entry found" in out
    cases = {c["id"]: c for c in load_cases(cases_path)}
    assert set(cases) == {"known", "acme", "pharmacy"}
    assert cases["acme"]["include"] == [0, 1, 2] and cases["acme"]["score_items"] is True
    assert cases["acme"]["split"] == "test"  # new proposals are held out by default
    assert cases["acme"]["expected"]["total"] == "29.50"
    assert cases["pharmacy"]["score_items"] is False  # matched on total only


def test_propose_looks_back_from_the_file_date(monkeypatch, tmp_path, journal):
    # No invoice date, and the file was saved three weeks after the bill: the entry
    # (2026-10-22) is before the file date, so the search must look back.
    receipt = tmp_path / "late-download.pdf"
    receipt.write_text("x")
    os.utime(receipt, (1_793_836_800, 1_793_836_800))  # 2026-11-04
    fake_extract(monkeypatch, {"late-download.pdf": make_invoice(invoice_date=None)})
    cases_path = tmp_path / "cases.jsonl"
    asyncio.run(propose([receipt], BackendConfig(), journal, cases_path, concurrency=1))
    [proposed] = load_cases(cases_path)
    assert proposed["payee"] == "ACME STORES"


def test_refresh(tmp_path, journal, capsys):
    cases_path = tmp_path / "cases.jsonl"
    good = {
        "id": "acme",
        "journal_line": 1,
        "date": "2026-10-22",
        "payee": "ACME STORES",
        "include": [0, 1],
        "expected": {},
    }
    moved = {
        "id": "gone",
        "journal_line": 1,
        "date": "2026-10-22",
        "payee": "Someone Else",
        "include": [0],
        "expected": {},
    }
    save_cases(cases_path, [good, moved])
    refresh(journal, cases_path)
    acme, gone = load_cases(cases_path)
    assert acme["expected"]["total"] == "25.50"
    assert gone["expected"] == {}
    assert "gone: journal line 1 no longer is" in capsys.readouterr().out


# --- run / compare ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "label"),
    [
        (BackendConfig(name="acp"), "acp"),
        (BackendConfig(name="openai", model="org/model"), "openai-org_model+text-rapidocr"),
        (BackendConfig(name="openai", text_hint=False, thinking=False), "openai-default+nothink"),
    ],
)
def test_run_scores_cases_and_saves_results(monkeypatch, tmp_path, capsys, config, label):
    fake_extract(
        monkeypatch, {"good.pdf": make_invoice(), "bad.pdf": RuntimeError("timeout"), "derived.pdf": RuntimeError("x")}
    )
    usage = {"prompt_tokens": 1, "completion_tokens": 7}
    original = evals.extract_invoice_async

    async def with_usage(path, config=None):
        result = await original(path, config)
        result.usage = usage
        return result

    monkeypatch.setattr(evals, "extract_invoice_async", with_usage)
    cases_path = tmp_path / "cases.jsonl"
    save_cases(
        cases_path,
        [
            case(id="good", file="good.pdf"),
            case(id="bad", file="bad.pdf"),
            case(id="derived", file="derived.pdf", score_items=False),
            case(id="proposed", file="good.pdf", status="proposed"),
        ],
    )

    out = asyncio.run(evals.run(config, cases_path, tmp_path / "runs", {"confirmed"}, concurrency=2, only=None))

    saved = json.loads(out.read_text())
    assert saved["backend"] == label and out.name.endswith(f"-{label}.json")
    results = {c["id"]: c for c in saved["cases"]}
    assert set(results) == {"good", "bad", "derived"}
    assert results["good"]["exact"] and results["good"]["extracted"]["_usage"] == usage
    assert results["bad"]["items_fn"] == 2 and results["bad"]["error"] == "timeout"
    assert results["derived"]["items_fn"] == 0
    printed = capsys.readouterr().out
    assert "7 tok" in printed and "exact 1/3" in printed


def test_run_filters_by_id(monkeypatch, tmp_path):
    fake_extract(monkeypatch, {"good.pdf": make_invoice()})
    cases_path = tmp_path / "cases.jsonl"
    save_cases(cases_path, [case(id="good-1", file="good.pdf"), case(id="other", file="missing.pdf")])
    out = asyncio.run(evals.run(BackendConfig(), cases_path, tmp_path / "runs", {"confirmed"}, 1, only="^good"))
    assert [c["id"] for c in json.loads(out.read_text())["cases"]] == ["good-1"]


def test_run_scores_one_split(monkeypatch, tmp_path):
    fake_extract(monkeypatch, {"good.pdf": make_invoice()})
    cases_path = tmp_path / "cases.jsonl"
    save_cases(
        cases_path,
        [case(id="tuned", file="good.pdf"), case(id="held-out", file="good.pdf", split="test")],  # no split = dev
    )
    for split, expected in (("dev", ["tuned"]), ("test", ["held-out"])):
        out = asyncio.run(evals.run(BackendConfig(), cases_path, tmp_path / "runs", {"confirmed"}, 1, None, split))
        saved = json.loads(out.read_text())
        assert [c["id"] for c in saved["cases"]] == expected
        assert saved["split"] == split and out.name.endswith(f"-acp-{split}.json")


def test_run_without_cases(tmp_path):
    with pytest.raises(SystemExit, match="no cases with status"):
        asyncio.run(evals.run(BackendConfig(), tmp_path / "none.jsonl", tmp_path, {"confirmed"}, 1, None))


def test_compare(tmp_path, capsys):
    def run_file(name, backend, cases):
        path = tmp_path / name
        path.write_text(json.dumps({"backend": backend, "summary": {"cases": len(cases)}, "cases": cases}))
        return path

    a = run_file("a.json", "acp", [
        {"id": "x", "ok": True, "exact": True, "total_ok": True, "seconds": 1.0},
        {"id": "y", "ok": False, "exact": False, "total_ok": False, "seconds": 2.0},
    ])  # fmt: skip
    b = run_file("b.json", "local", [
        {"id": "x", "ok": True, "exact": False, "total_ok": True, "seconds": 3.0},
        {"id": "z", "ok": True, "exact": False, "total_ok": False, "seconds": 4.0},
    ])  # fmt: skip
    compare([a, b])
    out = capsys.readouterr().out
    assert "exact 1.0s" in out and "total 3.0s" in out and "ERROR 2.0s" in out and "wrong 4.0s" in out
    assert "acp: {'cases': 2}" in out


# --- CLI dispatch --------------------------------------------------------------------


@pytest.fixture
def recorded(monkeypatch):
    calls = {}

    async def fake_propose(files, config, journal, cases_path, concurrency, split):
        calls["propose"] = (files, config.name, journal, cases_path, concurrency, split)

    async def fake_run(config, cases_path, runs_dir, statuses, concurrency, only, split, journal, use_model):
        calls["run"] = (config.name, cases_path, runs_dir, statuses, concurrency, only, split, journal, use_model)

    monkeypatch.setattr(evals, "propose", fake_propose)
    monkeypatch.setattr(evals, "run", fake_run)
    monkeypatch.setattr(
        evals, "refresh", lambda journal, cases_path: calls.setdefault("refresh", (journal, cases_path))
    )
    monkeypatch.setattr(evals, "compare", lambda runs: calls.setdefault("compare", runs))
    return calls


@pytest.mark.parametrize("command", [["propose", "a.pdf"], ["refresh"]])
def test_cli_requires_a_journal(recorded, monkeypatch, tmp_path, capsys, command):
    monkeypatch.delenv("LEDGER_AI_JOURNAL", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        evals.main(["--data-dir", str(tmp_path), *command])
    assert exit_info.value.code == 2
    assert "the journal is required" in capsys.readouterr().err
    assert not recorded


def test_cli_dispatch(recorded, tmp_path):
    common = ["--journal", str(tmp_path / "j.dat"), "--data-dir", str(tmp_path / "data")]
    cases_path = tmp_path / "data" / "cases.jsonl"

    assert evals.main([*common, "propose", "a.pdf", "-j", "2", "--backend", "openai"]) == 0
    files, backend, journal, path, concurrency, split = recorded["propose"]
    assert files[0].name == "a.pdf" and files[0].is_absolute()
    assert (backend, journal, path, concurrency, split) == ("openai", tmp_path / "j.dat", cases_path, 2, "test")
    evals.main([*common, "propose", "a.pdf", "--split", "dev"])
    assert recorded["propose"][-1] == "dev"

    evals.main([*common, "refresh"])
    assert recorded["refresh"] == (tmp_path / "j.dat", cases_path)

    evals.main([*common, "run", "--only", "x"])
    assert recorded["run"][3:] == ({"confirmed"}, 3, "x", None, None, False)
    evals.main([*common, "run", "--accounts", "--classify", "--backend", "openai"])
    assert recorded["run"][-2:] == (tmp_path / "j.dat", True)
    with pytest.raises(SystemExit):
        evals.main([*common, "run", "--classify", "--backend", "openai"])  # --classify needs --accounts
    evals.main([*common, "run", "--split", "test"])
    assert recorded["run"][6] == "test"  # the split
    evals.main([*common, "run", "--include-proposed"])
    assert recorded["run"][2:4] == (tmp_path / "data" / "runs", {"confirmed", "proposed"})

    evals.main([*common, "compare", "r1.json", "r2.json"])
    assert [p.name for p in recorded["compare"]] == ["r1.json", "r2.json"]


# --- known bugs ---------------------------------------------------------------------


def test_one_bad_case_does_not_abort_the_run(monkeypatch, tmp_path):
    good = make_invoice()
    bad = good.model_copy(update={"total": "₹10"})  # slipped past validation

    async def extract_invoice_async(path, config=None):
        invoice = bad if str(path) == "bad.pdf" else good
        return ExtractionResult(invoice=invoice, reconciliation=reconcile(good), attempts=1)

    monkeypatch.setattr(evals, "extract_invoice_async", extract_invoice_async)
    cases_path = tmp_path / "cases.jsonl"
    save_cases(cases_path, [case(id="good", file="good.pdf"), case(id="bad", file="bad.pdf")])
    out = asyncio.run(evals.run(BackendConfig(), cases_path, tmp_path / "runs", {"confirmed"}, 1, None))
    results = {c["id"]: c for c in json.loads(out.read_text())["cases"]}
    assert results["good"]["exact"] and not results["bad"]["ok"]


# --- account accuracy -------------------------------------------------------------------------

ACCOUNT_JOURNAL = """\
2026/10/01 * ACME STORES
    Expenses:Food:Widget                   INR 20.00  ;; Widget x2
    Liabilities:Card

2026/11/02 * ACME STORES
    Expenses:Food:Gadget                    INR 5.50  ;; Gadget
    Liabilities:Card
"""


def account_case(date, **overrides):
    items = [
        {"amount": "20.00", "account": "Expenses:Food:Widget", "note": "Widget"},
        {"amount": "5.50", "account": "Expenses:Food:Gadget", "note": "Gadget"},
        {"amount": "9.99", "account": "Expenses:Food:Other", "note": "not read by the model"},
    ]
    return case(id=f"c-{date}", file="good.pdf", date=date, expected={"total": "28.84", "items": items}, **overrides)


def run_with_accounts(monkeypatch, tmp_path, cases, use_model=False, invoice=None):
    fake_extract(monkeypatch, {"good.pdf": invoice or make_invoice()})
    journal = tmp_path / "accounts.dat"
    journal.write_text(ACCOUNT_JOURNAL)
    cases_path = tmp_path / "cases.jsonl"
    save_cases(cases_path, cases)
    config = BackendConfig(name="openai", base_url="http://x/v1")
    out = asyncio.run(
        evals.run(config, cases_path, tmp_path / "runs", {"confirmed"}, 1, None, None, journal, use_model)
    )
    return json.loads(out.read_text())


def test_accounts_are_scored_without_leakage(monkeypatch, tmp_path, capsys):
    saved = run_with_accounts(monkeypatch, tmp_path, [account_case("2026-11-02")])
    [scored] = saved["cases"]
    # Widget is known from October. Gadget's only history is the entry being scored (2026-11-02),
    # which the eval must not see, so it stays uncategorised.
    assert (scored["acct_history_ok"], scored["acct_uncategorized"], scored["acct_history_wrong"]) == (1, 1, 0)
    assert "from history 1/1 right   by model 0/0 right   uncategorized 1" in capsys.readouterr().out


def test_wrong_history_accounts_are_reported(monkeypatch, tmp_path):
    case_ = account_case("2026-11-03")
    case_["expected"]["items"][0]["account"] = "Expenses:Food:Toys"  # the journal disagrees this time
    [scored] = run_with_accounts(monkeypatch, tmp_path, [case_])["cases"]
    assert scored["acct_history_ok"] == 1 and scored["acct_history_wrong"] == 1  # Gadget right, Widget wrong
    assert "accounts Widget x2 Widget (journal Toys, history)" in scored["detail"]


def test_model_guesses_are_scored_separately(monkeypatch, tmp_path):
    async def fake_classify(draft, history, config):
        for p in draft.uncategorized:
            p.account, p.reason = "Expenses:Food:Gadget", evals.MODEL_GUESS
        return []

    monkeypatch.setattr(evals, "classify_with_backend", fake_classify)
    saved = run_with_accounts(monkeypatch, tmp_path, [account_case("2026-11-02")], use_model=True)
    [scored] = saved["cases"]
    assert (scored["acct_history_ok"], scored["acct_model_ok"], scored["acct_uncategorized"]) == (1, 1, 0)
    assert saved["backend"].endswith("+classify")


def test_model_guess_can_be_wrong(monkeypatch, tmp_path):
    async def fake_classify(draft, history, config):
        for p in draft.uncategorized:
            p.account, p.reason = "Expenses:Food:Toys", evals.MODEL_GUESS
        return []

    monkeypatch.setattr(evals, "classify_with_backend", fake_classify)
    [scored] = run_with_accounts(monkeypatch, tmp_path, [account_case("2026-11-02")], use_model=True)["cases"]
    assert scored["acct_model_wrong"] == 1 and "(journal Gadget, model)" in scored["detail"]


def test_missing_invoice_date_uses_the_journal_date(monkeypatch, tmp_path):
    [scored] = run_with_accounts(
        monkeypatch, tmp_path, [account_case("2026-11-03")], invoice=make_invoice(invoice_date=None)
    )["cases"]
    assert scored["acct_history_ok"] == 2


def test_no_entry_drafted(monkeypatch, tmp_path):
    def broken(*args, **kwargs):
        raise ValueError("bad invoice")

    monkeypatch.setattr(evals, "draft_entry", broken)
    [scored] = run_with_accounts(monkeypatch, tmp_path, [account_case("2026-11-03")])["cases"]
    assert "no entry drafted (bad invoice)" in scored["detail"]


def test_misread_items_are_not_scored_for_accounts(monkeypatch, tmp_path):
    misread = make_invoice(line_items=[*make_invoice().line_items, LineItem(description="Widget", amount="1.23")])
    [scored] = run_with_accounts(monkeypatch, tmp_path, [account_case("2026-11-03")], invoice=misread)["cases"]
    assert scored["acct_history_ok"] == 2 and scored["acct_history_wrong"] == 0  # 1.23 matches no journal posting
