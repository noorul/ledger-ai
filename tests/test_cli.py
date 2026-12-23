"""The `ledger-ai` command, with extraction replaced by a canned result."""

import json

import pytest
from conftest import make_invoice

from ledger_ai import cli
from ledger_ai.extract import ExtractionError, ExtractionResult
from ledger_ai.models import LineItem
from ledger_ai.reconcile import reconcile


def fake_extract(monkeypatch, invoice=None, error=None):
    seen = {}

    def extract_invoice(path, config):
        seen.update(path=path, config=config)
        if error:
            raise error
        return ExtractionResult(invoice=invoice, reconciliation=reconcile(invoice), attempts=1)

    monkeypatch.setattr(cli, "extract_invoice", extract_invoice)
    return seen


def test_flags_become_backend_config(monkeypatch, tmp_path):
    key = tmp_path / "key"
    key.write_text("k")
    seen = fake_extract(monkeypatch, make_invoice())
    cli.main([
        "inv.pdf", "--backend", "openai", "--base-url", "http://x/v1", "--model", "m", "--api-key-file", str(key),
        "--max-tokens", "100", "--no-text-hint", "--ocr", "apple", "--no-thinking", "--no-json-schema",
        "--acp-agent", "a",
    ])  # fmt: skip
    config = seen["config"]
    assert seen["path"] == "inv.pdf"
    assert (config.name, config.base_url, config.model, config.api_key) == ("openai", "http://x/v1", "m", "k")
    assert config.max_tokens == 100 and config.acp_agent == "a"
    assert not (config.text_hint or config.thinking or config.json_schema_mode)
    assert config.ocr == "apple"


def test_reconciling_invoice_summary(monkeypatch, capsys):
    invoice = make_invoice(notes="Tax inclusive")
    invoice.line_items.append(LineItem(description="Service", amount="0.00"))  # no qty x price column
    fake_extract(monkeypatch, invoice)
    assert cli.main(["inv.pdf"]) == 0
    out = capsys.readouterr().out
    assert "Acme Stores  #-  2026-10-21  (INR)" in out
    assert "2 x 10.00" in out
    assert "- discount: Promo" in out and "+ tax: GST" in out and "+ fee: Delivery" in out
    assert "notes: Tax inclusive" in out
    assert "OK: reconciles (1 attempt(s))" in out


def test_implied_round_off_is_shown(monkeypatch, capsys):
    fake_extract(monkeypatch, make_invoice(total="29.00"))  # items etc. add up to 28.84
    assert cli.main(["inv.pdf"]) == 0
    assert "round off (implied, not printed)" in capsys.readouterr().out


def test_mismatch_summary(monkeypatch, capsys):
    fake_extract(monkeypatch, make_invoice(total="30.00", invoice_number="INV-1"))
    assert cli.main(["inv.pdf"]) == 1
    out = capsys.readouterr().out
    assert "#INV-1" in out and "notes:" not in out
    assert "MISMATCH after 1 attempt(s)" in out and "off by 1.16" in out


@pytest.mark.parametrize(("total", "status"), [("28.84", 0), ("30.00", 1)])
def test_json_output(monkeypatch, capsys, total, status):
    fake_extract(monkeypatch, make_invoice(total=total))
    assert cli.main(["inv.pdf", "--json"]) == status
    assert json.loads(capsys.readouterr().out)["total"] == total


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ExtractionError("no such file"), "error: no such file"),
        (RuntimeError("boom"), "acp backend failed: RuntimeError"),
    ],
)
def test_errors_exit_with_status_2(monkeypatch, capsys, error, message):
    fake_extract(monkeypatch, error=error)
    assert cli.main(["inv.pdf"]) == 2
    assert message in capsys.readouterr().err


def test_bad_max_tokens_env_is_a_usage_error(monkeypatch):
    monkeypatch.setenv("LEDGER_AI_MAX_TOKENS", "lots")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["invoice.pdf"])
    assert exit_info.value.code == 2
