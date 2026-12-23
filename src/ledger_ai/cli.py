import argparse
import os
import sys

from ledger_ai.backends import read_api_key
from ledger_ai.extract import BackendConfig, ExtractionError, extract_invoice
from ledger_ai.ocr import DEFAULT_ENGINE, ENGINES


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
    add_backend_args(parser)
    args = parser.parse_args(argv)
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
        return 0
    print(f"\nMISMATCH after {result.attempts} attempt(s):")
    for p in rec.problems:
        print(f"  - {p}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
