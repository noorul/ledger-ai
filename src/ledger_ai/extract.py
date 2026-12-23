"""Read an invoice (PDF or image) with a model backend and reconcile the result.

The model replies with JSON, which is validated against `Invoice`. If the reply
isn't valid JSON for the schema, or the numbers don't add up, the problems are
sent back in the same conversation so the model can re-read the document;
whatever remains is reported to the caller rather than papered over.
"""

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from ledger_ai.backends import SUPPORTED_SUFFIXES, AcpConversation, BackendError, Conversation, OpenAIConversation
from ledger_ai.models import Invoice
from ledger_ai.ocr import DEFAULT_ENGINE
from ledger_ai.reconcile import Reconciliation, reconcile

INSTRUCTIONS = """\
You extract structured data from invoices and receipts for double-entry bookkeeping.

{document_hint}

Transcribe numbers exactly as printed; never compute or "fix" a value to make \
totals agree. If line amounts already include tax (tax-inclusive pricing), \
leave `taxes` empty and mention it in `notes`. Put discounts that are shown \
as separate lines below the items in `discounts`; a discount netted into a \
line's amount stays in that line. Use `notes` for anything you could not read \
or had to interpret.

Conventions:
- `total` is what the invoice asks the customer to pay: the amount after the \
discounts and round-off printed on it (labels such as Net Amount, Amount \
Payable, Bill Amount, Grand Total). When an invoice prints a gross or MRP \
total and a discount, `total` is the amount after the discount and the \
discount goes in `discounts`.
- How the bill was paid is not part of the invoice: ignore card, UPI, cash and \
wallet amounts, loyalty points redeemed, and "you saved" figures.
- Delivery, handling, packaging, platform and convenience charges go in \
`fees`, not `line_items`, even when they are printed as rows in the item table.
- One document can hold several invoices for the same order, for example \
separate tax invoices from different sellers on different pages. Extract the \
items, fees and discounts of all of them, set `total` to the sum of their \
totals (the one place where you add amounts yourself), leave `subtotal` empty \
and say so in `notes`.

Reply with a single JSON object matching this JSON Schema, inside one ```json \
fenced block, and nothing else:

{schema}"""

# One fenced block, matched lazily so several blocks in a reply stay separate.
# A full answer is at most a few thousand tokens; reasoning needs far more.
# Without reasoning, a reply that runs past MAX_TOKENS_DIRECT is a runaway
# repetition loop, and failing early leaves time for a retry or escalation.
MAX_TOKENS_THINKING = 32000
MAX_TOKENS_DIRECT = 8000

JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)


class ExtractionError(Exception):
    pass


@dataclass
class ExtractionResult:
    invoice: Invoice
    reconciliation: Reconciliation
    attempts: int
    usage: dict | None = None  # token counts, when the backend reports them


@dataclass
class BackendConfig:
    name: str = "acp"  # "acp" or "openai"
    acp_agent: str = "claude-agent-acp"
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None
    json_schema_mode: bool = True  # ask the server to constrain output to the schema
    max_tokens: int | None = None  # per reply; None = a default that depends on `thinking`
    text_hint: bool = True  # openai backend: send PDF text / photo OCR alongside the images
    ocr: str = DEFAULT_ENGINE  # openai backend: OCR engine for photos (see ledger_ai.ocr)
    thinking: bool = True  # openai backend: let the model reason before answering


def _parse_reply(reply: str) -> Invoice:
    blocks = JSON_FENCE.findall(reply)
    if blocks:
        payload = blocks[-1]  # a model that drafts and then corrects puts its final answer last
    else:
        start, end = reply.find("{"), reply.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("reply contains no JSON object")
        payload = reply[start : end + 1]
    return Invoice.model_validate(json.loads(payload))


async def _open(path: Path, config: BackendConfig) -> Conversation:
    if config.name == "acp":
        return await AcpConversation(path, config.acp_agent).start()
    if config.name == "openai":
        if not config.base_url:
            raise ExtractionError("openai backend needs a base URL (--base-url or LEDGER_AI_OPENAI_BASE_URL)")
        schema = Invoice.model_json_schema() if config.json_schema_mode else None
        return OpenAIConversation(
            path,
            config.base_url,
            config.model,
            config.api_key,
            json_schema=schema,
            max_tokens=config.max_tokens or (MAX_TOKENS_THINKING if config.thinking else MAX_TOKENS_DIRECT),
            text_hint=config.text_hint,
            ocr=config.ocr,
            thinking=config.thinking,
        )
    raise ExtractionError(f"unknown backend: {config.name}")


async def _run(conversation: Conversation, max_retries: int) -> ExtractionResult:
    message = INSTRUCTIONS.format(
        document_hint=conversation.document_hint,
        schema=json.dumps(Invoice.model_json_schema(), indent=2),
    )
    attempts = 0
    while True:
        attempts += 1
        reply = await conversation.send(message)

        try:
            invoice = _parse_reply(reply)
        except (ValueError, ValidationError) as e:
            if attempts > max_retries:
                raise ExtractionError(f"model reply is not a valid invoice: {e}") from e
            message = (
                f"Your reply could not be parsed as the requested JSON:\n{e}\n\n"
                "Reply again with only the ```json block."
            )
            continue

        result = reconcile(invoice)
        if result.ok or attempts > max_retries:
            return ExtractionResult(invoice=invoice, reconciliation=result, attempts=attempts)

        problems = "\n".join(f"- {p}" for p in result.problems)
        message = (
            "Your extraction does not reconcile:\n"
            f"{problems}\n\n"
            "Re-read the document and correct any misread or missed values "
            "(items, discounts, taxes, fees, rounding). If the invoice itself "
            "really doesn't add up, keep the printed values and say so in `notes`. "
            "Reply with only the corrected ```json block."
        )


def _checked_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ExtractionError(f"no such file: {resolved}")
    if resolved.suffix.lower() not in SUPPORTED_SUFFIXES:
        expected = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ExtractionError(f"unsupported file type: {resolved.suffix} (expected one of {expected})")
    return resolved


async def extract_invoice_async(
    path: str | Path, config: BackendConfig | None = None, max_retries: int = 1
) -> ExtractionResult:
    # File-system checks run in a worker thread so they don't block the event loop.
    path = await asyncio.to_thread(_checked_path, path)
    try:
        conversation = await _open(path, config or BackendConfig())
        try:
            result = await _run(conversation, max_retries)
            result.usage = getattr(conversation, "usage", None)
            return result
        finally:
            await conversation.aclose()
    except BackendError as e:
        raise ExtractionError(str(e)) from e


def extract_invoice(path: str | Path, config: BackendConfig | None = None, max_retries: int = 1) -> ExtractionResult:
    return asyncio.run(extract_invoice_async(path, config, max_retries=max_retries))
