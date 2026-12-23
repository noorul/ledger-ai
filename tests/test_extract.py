"""The extraction loop, tested against a fake model that returns scripted replies."""

import asyncio
import json

import pytest
from conftest import make_invoice

from ledger_ai import extract
from ledger_ai.backends import BackendError
from ledger_ai.extract import BackendConfig, ExtractionError, _open, _parse_reply, _run
from ledger_ai.models import LineItem


class FakeConversation:
    """Stands in for a model: replies come from a script, sent messages are recorded."""

    document_hint = "The invoice is attached."

    def __init__(self, replies: list[str], usage: dict | None = None) -> None:
        self.replies = list(replies)
        self.sent: list[str] = []
        self.closed = False
        if usage is not None:
            self.usage = usage

    async def send(self, text: str) -> str:
        self.sent.append(text)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def aclose(self) -> None:
        self.closed = True


def fenced(invoice) -> str:
    return f"Here you go:\n```json\n{invoice.model_dump_json()}\n```"


GOOD = fenced(make_invoice())
UNBALANCED = fenced(make_invoice(total="99.00"))


# --- _parse_reply -------------------------------------------------------------


def test_parse_fenced_reply():
    assert _parse_reply(GOOD).total == "28.84"


def test_parse_bare_json_reply():
    assert _parse_reply("Sure. " + make_invoice().model_dump_json() + " Done.").vendor == "Acme Stores"


@pytest.mark.parametrize("reply", ["no json here", "} backwards {"])
def test_parse_reply_without_json_object(reply):
    with pytest.raises(ValueError, match="no JSON object"):
        _parse_reply(reply)


# --- _run: the retry-with-feedback loop -----------------------------------------


def run(conversation, max_retries=1):
    return asyncio.run(_run(conversation, max_retries))


def test_first_reply_reconciles():
    conv = FakeConversation([GOOD])
    result = run(conv)
    assert result.reconciliation.ok and result.attempts == 1
    assert "The invoice is attached." in conv.sent[0]
    assert '"line_items"' in conv.sent[0]  # the JSON schema is in the prompt


def test_unparseable_reply_is_retried_with_the_error():
    conv = FakeConversation(["not json", GOOD])
    result = run(conv)
    assert result.attempts == 2
    assert "could not be parsed" in conv.sent[1]


def test_schema_violation_is_retried():
    conv = FakeConversation(['```json\n{"vendor": "x"}\n```', GOOD])
    assert run(conv).attempts == 2
    assert "validation error" in conv.sent[1]


def test_gives_up_after_max_retries_of_bad_json():
    conv = FakeConversation(["nope", "still nope"])
    with pytest.raises(ExtractionError, match="not a valid invoice"):
        run(conv)


def test_mismatch_is_sent_back_and_corrected():
    conv = FakeConversation([UNBALANCED, GOOD])
    result = run(conv)
    assert result.reconciliation.ok and result.attempts == 2
    assert "does not reconcile" in conv.sent[1] and "total is 99.00" in conv.sent[1]


def test_persistent_mismatch_is_returned_not_hidden():
    result = run(FakeConversation([UNBALANCED, UNBALANCED]))
    assert not result.reconciliation.ok and result.attempts == 2


# --- _open: choosing a backend --------------------------------------------------


def test_open_acp_starts_an_agent(monkeypatch, png):
    class FakeAcp:
        def __init__(self, path, command):
            self.args = (path, command)

        async def start(self):
            return self

    monkeypatch.setattr(extract, "AcpConversation", FakeAcp)
    conv = asyncio.run(_open(png, BackendConfig(name="acp", acp_agent="my-agent")))
    assert conv.args == (png, "my-agent")


def test_open_openai_needs_a_base_url(png):
    with pytest.raises(ExtractionError, match="base URL"):
        asyncio.run(_open(png, BackendConfig(name="openai")))


@pytest.mark.parametrize("schema_mode", [True, False])
def test_open_openai_passes_settings(monkeypatch, png, schema_mode):
    seen = {}

    def fake_openai(path, base_url, model, api_key, **kwargs):
        seen.update(path=path, base_url=base_url, model=model, api_key=api_key, **kwargs)
        return "conversation"

    monkeypatch.setattr(extract, "OpenAIConversation", fake_openai)
    config = BackendConfig(
        name="openai", base_url="http://x/v1", model="m", api_key="k",
        json_schema_mode=schema_mode, max_tokens=123, text_hint=False, thinking=False,
    )  # fmt: skip
    assert asyncio.run(_open(png, config)) == "conversation"
    assert seen["base_url"] == "http://x/v1" and seen["max_tokens"] == 123
    assert seen["text_hint"] is False and seen["thinking"] is False
    assert (seen["json_schema"] is not None) is schema_mode


@pytest.mark.parametrize(("thinking", "limit"), [(True, 32000), (False, 8000)])
def test_default_token_limit_depends_on_thinking(monkeypatch, png, thinking, limit):
    seen = {}
    monkeypatch.setattr(extract, "OpenAIConversation", lambda *args, **kwargs: seen.update(kwargs))
    asyncio.run(_open(png, BackendConfig(name="openai", base_url="http://x/v1", thinking=thinking)))
    assert seen["max_tokens"] == limit


def test_open_unknown_backend(png):
    with pytest.raises(ExtractionError, match="unknown backend"):
        asyncio.run(_open(png, BackendConfig(name="carrier-pigeon")))


# --- extract_invoice(_async): file checks, cleanup, error mapping ---------------


def use_fake_backend(monkeypatch, conv):
    async def fake_open(path, config):
        fake_open.config = config
        return conv

    monkeypatch.setattr(extract, "_open", fake_open)
    return fake_open


def test_missing_file(tmp_path):
    with pytest.raises(ExtractionError, match="no such file"):
        extract.extract_invoice(tmp_path / "nope.pdf")


def test_unsupported_file_type(tmp_path):
    doc = tmp_path / "invoice.docx"
    doc.write_text("x")
    with pytest.raises(ExtractionError, match="unsupported file type"):
        extract.extract_invoice(doc)


def test_extract_invoice_end_to_end_with_fake_model(monkeypatch, png):
    conv = FakeConversation([GOOD], usage={"prompt_tokens": 10, "completion_tokens": 5})
    fake_open = use_fake_backend(monkeypatch, conv)
    result = extract.extract_invoice(png)
    assert result.invoice.vendor == "Acme Stores"
    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 5}
    assert conv.closed
    assert fake_open.config == BackendConfig()  # default config when none is given


def test_backend_without_usage(monkeypatch, png):
    use_fake_backend(monkeypatch, FakeConversation([GOOD]))
    assert extract.extract_invoice(png).usage is None


def test_backend_error_during_conversation_is_reported_and_closed(monkeypatch, png):
    conv = FakeConversation([BackendError("server down")])
    use_fake_backend(monkeypatch, conv)
    with pytest.raises(ExtractionError, match="server down"):
        extract.extract_invoice(png)
    assert conv.closed


def test_backend_error_while_opening(monkeypatch, png):
    async def failing_open(path, config):
        raise BackendError("agent not found")

    monkeypatch.setattr(extract, "_open", failing_open)
    with pytest.raises(ExtractionError, match="agent not found"):
        extract.extract_invoice(png)


def test_invoice_json_round_trips():
    # The prompt embeds the schema; make sure it stays valid JSON.
    assert json.loads(json.dumps(extract.Invoice.model_json_schema()))["title"] == "Invoice"


# --- malformed amounts ------------------------------------------------------------


@pytest.mark.parametrize(
    "update",
    [
        {"total": "NaN"},
        {"line_items": [LineItem.model_construct(description="Egg", amount="₹180")]},
        {"total": "1.234,50"},
    ],
    ids=["nan-total", "currency-symbol", "european"],
)
def test_bad_amount_is_sent_back_to_the_model(update):
    # model_copy skips validation, so this is the raw JSON a model could send.
    bad = make_invoice().model_copy(update=update)
    conv = FakeConversation([fenced(bad), GOOD])
    result = run(conv)
    assert result.attempts == 2 and result.reconciliation.ok
    assert "could not be parsed" in conv.sent[1] and "should match pattern" in conv.sent[1]


def test_last_fenced_block_wins():
    reply = 'Draft:\n```json\n{"oops": }\n```\nFinal:\n' + fenced(make_invoice())
    assert _parse_reply(reply).total == "28.84"
