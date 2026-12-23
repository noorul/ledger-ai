import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from ledger_ai.backends import BackendError, complete_json, read_api_key
from ledger_ai.classify import MODEL_GUESS, classify
from ledger_ai.entry import Draft, History, draft_entry, validate
from ledger_ai.extract import BackendConfig, ExtractionError, extract_invoice
from ledger_ai.models import Invoice
from ledger_ai.ocr import DEFAULT_ENGINE, ENGINES
from ledger_ai.reconcile import Reconciliation


def add_backend_args(parser: argparse.ArgumentParser) -> None:
    env = os.environ.get
    parser.add_argument("--backend", choices=["acp", "openai"], default=env("LEDGER_AI_BACKEND", "acp"))
    acp = parser.add_argument_group("acp backend")
    acp.add_argument("--acp-agent", default=env("LEDGER_AI_ACP_AGENT", "claude-agent-acp"), help="ACP agent command")
    oai = parser.add_argument_group("openai backend (OpenAI-compatible server, e.g. llama-server)")
    oai.add_argument("--base-url", default=env("LEDGER_AI_OPENAI_BASE_URL"), help="e.g. http://127.0.0.1:8080/v1")
    oai.add_argument("--model", default=env("LEDGER_AI_OPENAI_MODEL"))
    oai.add_argument(
        "--api-key-file",
        default=env("LEDGER_AI_OPENAI_API_KEY_FILE"),
        help="file containing the API key (or set LEDGER_AI_OPENAI_API_KEY)",
    )
    oai.add_argument(
        "--max-tokens",
        type=int,
        default=env("LEDGER_AI_MAX_TOKENS"),
        help="per reply, reasoning included (default: 32000 with thinking, 8000 without)",
    )
    oai.add_argument("--no-text-hint", action="store_true", help="don't send PDF text / photo OCR alongside the images")
    oai.add_argument(
        "--ocr",
        choices=sorted(ENGINES),
        default=env("LEDGER_AI_OCR", DEFAULT_ENGINE),
        help=f"OCR engine for photos (default: {DEFAULT_ENGINE})",
    )
    oai.add_argument("--no-thinking", action="store_true", help="ask the model to answer without a reasoning phase")
    oai.add_argument(
        "--no-json-schema", action="store_true", help="don't ask the server to constrain output to the schema"
    )


def config_from_args(args: argparse.Namespace) -> BackendConfig:
    return BackendConfig(
        name=args.backend,
        acp_agent=args.acp_agent,
        base_url=args.base_url,
        model=args.model,
        api_key=read_api_key(None, args.api_key_file),
        json_schema_mode=not args.no_json_schema,
        max_tokens=args.max_tokens,
        text_hint=not args.no_text_hint,
        ocr=args.ocr,
        thinking=not args.no_thinking,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ledger-ai", description="Parse an invoice and check that it reconciles.")
    parser.add_argument("invoice", help="path to a PDF or image (png/jpg/webp/gif)")
    parser.add_argument("--json", action="store_true", help="print only the extracted invoice as JSON")
    entry = parser.add_argument_group("ledger entry (a draft; nothing is written to the journal)")
    entry.add_argument("--entry", action="store_true", help="also draft a ledger entry from the journal's history")
    entry.add_argument("--journal", default=os.environ.get("LEDGER_AI_JOURNAL"), help="journal to learn accounts from")
    entry.add_argument("--payment-account", help="account the bill was paid from (default: suggested from history)")
    entry.add_argument("--entry-json", action="store_true", help="print the draft as JSON for ledger-add's insert.py")
    entry.add_argument(
        "--classify",
        action="store_true",
        help="ask the model to categorise items the history leaves uncategorised (openai backend)",
    )
    add_backend_args(parser)
    args = parser.parse_args(argv)
    if (args.entry or args.entry_json) and not args.journal:
        parser.error("--entry needs the journal: pass --journal or set LEDGER_AI_JOURNAL")
    if args.classify and args.backend != "openai":
        parser.error("--classify needs the openai backend")
    config = config_from_args(args)

    try:
        result = extract_invoice(args.invoice, config)
    except ExtractionError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # transport / agent errors
        print(f"error: {args.backend} backend failed: {e!r}", file=sys.stderr)
        return 2

    inv, rec = result.invoice, result.reconciliation
    if args.entry_json:
        return print_entry(args, config, inv, rec, as_json=True)
    if args.json:
        print(inv.model_dump_json(indent=2))
        return 0 if rec.ok else 1

    print(f"{inv.vendor}  #{inv.invoice_number or '-'}  {inv.invoice_date or '-'}  ({inv.currency})")
    for li in inv.line_items:
        qty = f"{li.quantity} x {li.unit_price}" if li.quantity and li.unit_price else ""
        print(f"  {li.description[:48]:<48} {qty:>18} {li.amount:>12}")
    print(f"  {'lines sum':<67} {rec.lines_sum:>12}")
    for label, charges, sign in (("discount", inv.discounts, "-"), ("tax", inv.taxes, "+"), ("fee", inv.fees, "+")):
        for c in charges:
            print(f"  {f'{sign} {label}: {c.label}':<67} {c.amount:>12}")
    print(f"  {'computed total':<67} {rec.computed_total:>12}")
    if rec.round_off:
        print(f"  {'round off (implied, not printed)':<67} {rec.round_off:>12}")
    print(f"  {'stated total':<67} {rec.stated_total:>12}")
    if inv.notes:
        print(f"\nnotes: {inv.notes}")

    if rec.ok:
        print(f"\nOK: reconciles ({result.attempts} attempt(s))")
    else:
        print(f"\nMISMATCH after {result.attempts} attempt(s):")
        for p in rec.problems:
            print(f"  - {p}")
    status = 0 if rec.ok else 1
    if args.entry:
        status = max(status, print_entry(args, config, inv, rec))
    return status


async def classify_with_backend(draft: Draft, history: History, config: BackendConfig) -> list[str]:
    async def ask(prompt: str, schema: dict) -> str:
        assert config.base_url  # checked when the backend was used for extraction
        return await complete_json(
            config.base_url, config.model, config.api_key, prompt, schema, thinking=config.thinking
        )

    try:
        return await classify(draft, history, ask, today=draft.date)
    except BackendError as e:
        return [f"categorising with the model failed ({e}); items left uncategorised"]


def print_entry(
    args: argparse.Namespace, config: BackendConfig, inv: Invoice, rec: Reconciliation, as_json: bool = False
) -> int:
    journal = Path(args.journal).expanduser()
    history = History.load(journal)
    try:
        draft = draft_entry(inv, rec, history, args.payment_account)
    except ValueError as e:
        print(f"error: cannot draft an entry: {e}", file=sys.stderr)
        return 2
    if args.classify:
        draft.warnings += asyncio.run(classify_with_backend(draft, history, config))
    if as_json:
        print(json.dumps([draft.to_insert_json()], indent=2, ensure_ascii=False))
        return 0 if rec.ok else 1
    problems = validate(draft, journal)
    print("\nDraft ledger entry (not written to the journal):\n")
    print(draft.render())
    print()
    if draft.payment_suggested:
        print(f"- payment account suggested from past {draft.payee} entries: confirm, or pass --payment-account")
    guesses = [p for p in draft.postings if p.reason == MODEL_GUESS]
    if guesses:
        print(f"- {len(guesses)} item(s) categorised by the model, marked '{MODEL_GUESS}': check them")
    if draft.uncategorized:
        print(f"- {len(draft.uncategorized)} item(s) in {draft.uncategorized[0].account}: categorise them by hand")
    for warning in draft.warnings:
        print(f"- warning: {warning}")
    print("- ledger --pedantic: " + ("OK" if not problems else "\n    ".join(["FAILED", *problems])))
    return 0 if rec.ok and not problems else 1


if __name__ == "__main__":
    sys.exit(main())
