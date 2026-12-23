"""Model categorisation of uncategorised items, with the model faked."""

import asyncio
import functools
import json
from datetime import date

import httpx
import pytest
from conftest import make_invoice
from test_entry import DECLARATIONS

from ledger_ai import cli
from ledger_ai.backends import BackendError, complete_json
from ledger_ai.classify import MODEL_GUESS, account_catalog, build_prompt, choice_schema, classify
from ledger_ai.entry import UNCATEGORIZED, History, draft_entry
from ledger_ai.extract import ExtractionResult
from ledger_ai.models import LineItem
from ledger_ai.reconcile import reconcile

JOURNAL = """\
include declarations.dat

2024/01/10 * Old Shop
    Expenses:Food:Water                    INR 20.00  ;; Old water can
    Assets:Bank

2026/10/01 * CORNER GROCERY
    Expenses:Food:Grocery:Snacks           INR 50.00  ;; Lays chilli
    Expenses:Food:Grocery:Snacks           INR 20.00  ;; Rusk
    Expenses:Treat                         INR 99.00  ;; Party
    Liabilities:CreditCard

2026/11/01 * CORNER GROCERY
    Expenses:Food:Grocery:Snacks           INR 30.00  ;; Popcorn
    Expenses:Food:Grocery:Snacks           INR 30.00  ;; Popcorn
    Expenses:Food:Grocery:Snacks           INR 10.00  ;; Chips
    Expenses:Food:Grocery:Chocolate        INR 10.00  ;; Dairy Milk
    Expenses:Food:Grocery:NotDeclared      INR 10.00  ;; Mystery
    Liabilities:CreditCard
"""
TODAY = date(2026, 12, 23)


@pytest.fixture
def history(tmp_path):
    (tmp_path / "declarations.dat").write_text(DECLARATIONS)
    path = tmp_path / "accounts.dat"
    path.write_text(JOURNAL)
    return History.load(path)


# --- the catalog the model chooses from -------------------------------------------------


def test_catalog_has_recent_shop_accounts_most_used_first(history):
    catalog = account_catalog(history, TODAY)
    # Old (2024) Food:Water, non-shop Expenses:Treat and the undeclared account are left out.
    assert [(e.account, e.uses) for e in catalog] == [
        ("Expenses:Food:Grocery:Snacks", 5),
        ("Expenses:Food:Grocery:Chocolate", 1),
    ]
    assert catalog[0].examples == ["Popcorn", "Chips", "Lays chilli"]  # newest entries first, no repeats, at most 3


def test_prompt_and_schema(history):
    catalog = account_catalog(history, TODAY)
    prompt = build_prompt(["Milky bar x2", "Orange wafers"], catalog)
    assert "- Expenses:Food:Grocery:Snacks  (used 5 times; e.g. Popcorn; Chips; Lays chilli)" in prompt
    assert f"- {UNCATEGORIZED}" in prompt and "1. Milky bar x2\n2. Orange wafers" in prompt
    enum = choice_schema(catalog)["properties"]["choices"]["items"]["properties"]["account"]["enum"]
    assert enum == ["Expenses:Food:Grocery:Snacks", "Expenses:Food:Grocery:Chocolate", UNCATEGORIZED]


# --- applying the model's choices ---------------------------------------------------------------


def draft_with_new_items(history):
    items = [
        LineItem(description="Milky bar", amount="20.00"),
        LineItem(description="Orange wafers", amount="10.00"),
        LineItem(description="Strange gadget", amount="5.00"),
    ]
    inv = make_invoice(
        vendor="Corner Grocery", line_items=items, subtotal=None, discounts=[], taxes=[], fees=[], total="35.00"
    )
    return draft_entry(inv, reconcile(inv), history, "Liabilities:CreditCard")


def fake_model(reply, seen=None):
    async def ask(prompt, schema):
        if seen is not None:
            seen.append((prompt, schema))
        return reply if isinstance(reply, str) else json.dumps(reply)

    return ask


def test_model_choices_are_applied_and_marked(history):
    draft = draft_with_new_items(history)
    reply = {
        "choices": [
            {"item": 1, "account": "Expenses:Food:Grocery:Chocolate"},
            {"item": 2, "account": "Expenses:Food:Grocery:Snacks"},
            {"item": 3, "account": UNCATEGORIZED},  # the model isn't sure: stays as it was
            {"item": 9, "account": "Expenses:Food:Grocery:Snacks"},  # no such item: ignored
            {"item": 1, "account": "Expenses:Invented"},  # not in the catalog: ignored
        ]
    }
    seen = []
    assert asyncio.run(classify(draft, history, fake_model(reply, seen), TODAY)) == []
    items = [(p.account, p.reason) for p in draft.postings if p.item]
    assert items == [
        ("Expenses:Food:Grocery:Chocolate", MODEL_GUESS),
        ("Expenses:Food:Grocery:Snacks", MODEL_GUESS),
        (UNCATEGORIZED, "new item"),
    ]
    [(prompt, _)] = seen
    assert "1. Milky bar\n2. Orange wafers\n3. Strange gadget" in prompt


def test_unreadable_reply_leaves_items_uncategorised(history):
    draft = draft_with_new_items(history)
    warnings = asyncio.run(classify(draft, history, fake_model("not json"), TODAY))
    assert warnings and "could not be read" in warnings[0]
    assert len(draft.uncategorized) == 3


def test_nothing_to_ask(history):
    seen = []
    draft = draft_with_new_items(history)
    for p in draft.postings:
        p.account = "Expenses:Food:Grocery:Snacks"
    assert asyncio.run(classify(draft, history, fake_model({}, seen), TODAY)) == []
    draft = draft_with_new_items(history)
    assert asyncio.run(classify(draft, history, fake_model({}, seen), date(2030, 1, 1))) == []  # nothing recent
    assert seen == []


# --- the JSON chat request ------------------------------------------------------------------------


def server(monkeypatch, response):
    requests = []

    def handler(request):
        requests.append(request)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(
        httpx, "AsyncClient", functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    )
    return requests


def ask(**kwargs):
    return asyncio.run(complete_json("http://llm/v1/", prompt="hi", schema={"type": "object"}, **kwargs))


def test_complete_json_request(monkeypatch):
    requests = server(monkeypatch, httpx.Response(200, json={"choices": [{"message": {"content": '{"a": 1}'}}]}))
    assert ask(model="qwen", api_key="k") == '{"a": 1}'
    body = json.loads(requests[0].content)
    assert (
        str(requests[0].url) == "http://llm/v1/chat/completions" and requests[0].headers["Authorization"] == "Bearer k"
    )
    assert body["model"] == "qwen" and body["temperature"] == 0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}


def test_complete_json_minimal_request(monkeypatch):
    requests = server(monkeypatch, httpx.Response(200, json={"choices": [{"message": {"content": None}}]}))
    assert ask(model=None, api_key=None, thinking=True) == ""
    body = json.loads(requests[0].content)
    assert "Authorization" not in requests[0].headers and not {"model", "chat_template_kwargs"} & body.keys()


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.ConnectError("refused"), "failed"),
        (httpx.Response(500, text="boom"), "returned 500"),
        (httpx.Response(200, json={"error": "x"}), "unexpected response"),
    ],
)
def test_complete_json_errors(monkeypatch, response, message):
    server(monkeypatch, response)
    with pytest.raises(BackendError, match=message):
        ask(model=None, api_key=None)


# --- the ledger-ai command ---------------------------------------------------------------------------


@pytest.fixture
def cli_setup(monkeypatch, tmp_path):
    (tmp_path / "declarations.dat").write_text(DECLARATIONS)
    journal = tmp_path / "accounts.dat"
    journal.write_text(JOURNAL)
    items = [LineItem(description="Milky bar", amount="20.00")]
    inv = make_invoice(vendor="Corner Grocery", invoice_date="2026-12-23", line_items=items, subtotal=None,
                       discounts=[], taxes=[], fees=[], total="20.00")  # fmt: skip
    monkeypatch.setattr(cli, "extract_invoice", lambda path, config: ExtractionResult(inv, reconcile(inv), 1))
    monkeypatch.setattr(cli, "validate", lambda draft, journal: [])
    return [
        "r.jpg",
        "--entry",
        "--classify",
        "--backend",
        "openai",
        "--base-url",
        "http://llm/v1",
        "--journal",
        str(journal),
    ]


def test_cli_classify(monkeypatch, capsys, cli_setup):
    async def complete_json(base_url, model, api_key, prompt, schema, thinking):
        return json.dumps({"choices": [{"item": 1, "account": "Expenses:Food:Grocery:Chocolate"}]})

    monkeypatch.setattr(cli, "complete_json", complete_json)
    assert cli.main(cli_setup) == 0
    out = capsys.readouterr().out
    assert "Expenses:Food:Grocery:Chocolate" in out and "Milky bar (model guess)" in out
    assert "1 item(s) categorised by the model" in out


def test_cli_classify_backend_failure(monkeypatch, capsys, cli_setup):
    async def complete_json(*args, **kwargs):
        raise BackendError("server down")

    monkeypatch.setattr(cli, "complete_json", complete_json)
    cli.main(cli_setup)
    out = capsys.readouterr().out
    assert "categorising with the model failed (server down)" in out and "in Expenses:Uncategorized" in out


def test_cli_classify_needs_the_openai_backend(capsys):
    with pytest.raises(SystemExit):
        cli.main(["r.jpg", "--entry", "--classify", "--journal", "j.dat", "--backend", "acp"])
    assert "--classify needs the openai backend" in capsys.readouterr().err
