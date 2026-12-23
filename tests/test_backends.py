"""Backends, tested with fakes: a fake ACP agent process and a fake HTTP server."""

import asyncio
import base64
import functools
import io
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    ImageContentBlock,
    PermissionOption,
    TextContentBlock,
    ToolCallUpdate,
)
from PIL import Image

from ledger_ai import backends
from ledger_ai.backends import (
    AcpConversation,
    BackendError,
    OpenAIConversation,
    _ReadOnlyClient,
    document_images,
    read_api_key,
)
from ledger_ai.textlayer import DocumentText

# --- ACP client side: permissions and reply collection -----------------------------

OPTIONS = [
    PermissionOption(option_id="yes", name="Allow", kind="allow_once"),
    PermissionOption(option_id="no", name="Reject", kind="reject_once"),
]


def decide(kind, options=OPTIONS):
    client = _ReadOnlyClient()
    tool_call = ToolCallUpdate(tool_call_id="t1", kind=kind)
    return asyncio.run(client.request_permission("s", tool_call, options)).outcome


def test_read_tools_are_allowed():
    assert decide("read").option_id == "yes"


def test_other_tools_are_rejected():
    assert decide("edit").option_id == "no"


def test_no_matching_option_cancels():
    assert decide("read", options=OPTIONS[1:]).outcome == "cancelled"


def test_collects_only_text_message_chunks():
    client = _ReadOnlyClient()
    text = lambda t: TextContentBlock(type="text", text=t)  # noqa: E731
    updates = [
        AgentMessageChunk(session_update="agent_message_chunk", content=text("Hel")),
        AgentThoughtChunk(session_update="agent_thought_chunk", content=text("thinking...")),
        AgentMessageChunk(
            session_update="agent_message_chunk",
            content=ImageContentBlock(type="image", data="AA==", mime_type="image/png"),
        ),
        AgentMessageChunk(session_update="agent_message_chunk", content=text("lo")),
    ]
    for update in updates:
        asyncio.run(client.session_update("s", update))
    client.on_connect(None)
    assert client.take_reply() == "Hello"
    assert client.take_reply() == ""  # taking the reply clears it


# --- ACP conversation with a fake agent process -------------------------------------


class FakeAgentConnection:
    def __init__(self, client, stop_reason="end_turn"):
        self.client = client
        self.stop_reason = stop_reason
        self.calls = []

    async def initialize(self, **kwargs):
        self.calls.append("initialize")

    async def new_session(self, cwd, mcp_servers):
        self.calls.append(("new_session", cwd))
        return SimpleNamespace(session_id="session-1")

    async def prompt(self, session_id, prompt):
        self.calls.append(("prompt", session_id, prompt[0].text))
        self.client.chunks.append("the reply")
        return SimpleNamespace(stop_reason=self.stop_reason)


def fake_spawn(monkeypatch, stop_reason="end_turn"):
    state = {}

    @asynccontextmanager
    async def spawn(client, command, cwd):
        state["conn"] = FakeAgentConnection(client, stop_reason)
        state["command"] = command
        yield state["conn"], None
        state["closed"] = True

    monkeypatch.setattr(backends, "spawn_agent_process", spawn)
    return state


def test_acp_conversation(monkeypatch, png):
    state = fake_spawn(monkeypatch)

    async def go():
        conv = await AcpConversation(png, "agent-cmd").start()
        reply = await conv.send("hello")
        await conv.aclose()
        return conv, reply

    conv, reply = asyncio.run(go())
    assert reply == "the reply"
    assert str(png) in conv.document_hint
    assert state["command"] == "agent-cmd" and state["closed"]
    assert state["conn"].calls == ["initialize", ("new_session", str(png.parent)), ("prompt", "session-1", "hello")]


def test_acp_agent_stopping_early_is_an_error(monkeypatch, png):
    fake_spawn(monkeypatch, stop_reason="max_tokens")

    async def go():
        conv = await AcpConversation(png, "agent-cmd").start()
        try:
            await conv.send("hello")
        finally:
            await conv.aclose()

    with pytest.raises(BackendError, match="stopped early"):
        asyncio.run(go())


def test_missing_acp_agent(monkeypatch, png):
    @asynccontextmanager
    async def spawn(client, command, cwd):
        raise FileNotFoundError(command)
        yield  # pragma: no cover

    monkeypatch.setattr(backends, "spawn_agent_process", spawn)
    with pytest.raises(BackendError, match="not found"):
        asyncio.run(AcpConversation(png, "nope").start())


# --- Documents as images ------------------------------------------------------------


def test_image_is_sent_as_is(png):
    [url] = document_images(png)
    assert url.startswith("data:image/png;base64,")


def test_scanned_pdf_keeps_its_resolution_for_the_model(scan_pdf):
    [url] = document_images(scan_pdf)
    image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    width, height = image.size  # the scan's full resolution, not 266 x 1440 from the page size alone
    assert width == 604 and height == pytest.approx(3264, rel=0.01)


def test_pdf_pages_are_rendered_to_png(text_pdf):
    [url] = document_images(text_pdf, scale=0.5)
    assert url.startswith("data:image/png;base64,")


# --- OpenAI-compatible conversation with a fake HTTP server --------------------------


def fake_server(monkeypatch, *responses):
    """Route the backend's httpx client to a handler that replays `responses`."""
    requests = []
    replies = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "AsyncClient", functools.partial(httpx.AsyncClient, transport=transport))
    return requests


def chat(content, finish_reason="stop", reasoning=None, usage=True):
    message = {"content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    body = {"choices": [{"message": message, "finish_reason": finish_reason}]}
    if usage:
        body["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}
    return httpx.Response(200, json=body)


def with_text(monkeypatch, doc_text):
    """Fake document text; returns the list of OCR engine names it was asked to use."""
    engines = []

    def document_text(path, engine):
        engines.append(engine.name)
        return doc_text

    monkeypatch.setattr(backends, "document_text", document_text)
    return engines


def converse(conv, *messages):
    async def go():
        try:
            return [await conv.send(m) for m in messages]
        finally:
            await conv.aclose()

    return asyncio.run(go())


def test_openai_first_message_carries_images_text_and_settings(monkeypatch, text_pdf):
    with_text(monkeypatch, DocumentText("TOTAL 28.84", "pdf"))
    requests = fake_server(monkeypatch, chat("first"), chat("second", reasoning="hmm"))
    conv = OpenAIConversation(
        text_pdf, "http://llm/v1/", "qwen", "secret", json_schema={"type": "object"}, max_tokens=500, thinking=False
    )
    assert "embedded text" in conv.document_hint
    assert converse(conv, "extract", "again") == ["first", "second"]

    first = json.loads(requests[0].content)
    assert str(requests[0].url) == "http://llm/v1/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer secret"
    assert first["model"] == "qwen" and first["max_tokens"] == 500 and first["temperature"] == 0
    assert first["chat_template_kwargs"] == {"enable_thinking": False}
    assert first["response_format"]["json_schema"]["schema"] == {"type": "object"}
    parts = first["messages"][0]["content"]
    assert parts[0]["type"] == "image_url"
    assert parts[1] == {"type": "text", "text": "extract"}
    assert "PDF text layer" in parts[2]["text"] and "TOTAL 28.84" in parts[2]["text"]

    second = json.loads(requests[1].content)
    assert second["messages"][1] == {"role": "assistant", "content": "first"}
    assert second["messages"][2] == {"role": "user", "content": "again"}
    assert conv.usage == {"prompt_tokens": 200, "completion_tokens": 40}
    assert conv.reasoning_chars == 3


def test_openai_ocr_hint(monkeypatch, png):
    engines = with_text(monkeypatch, DocumentText("TOTAL 28", "ocr"))
    requests = fake_server(monkeypatch, chat("ok"))
    conv = OpenAIConversation(png, "http://llm/v1", None, None, ocr="apple")
    assert engines == ["apple"]
    assert "OCR" in conv.document_hint
    converse(conv, "extract")
    assert "OCR text (may contain errors)" in json.loads(requests[0].content)["messages"][0]["content"][2]["text"]


def test_openai_minimal_request(monkeypatch, png):
    requests = fake_server(monkeypatch, chat(None, usage=False))
    conv = OpenAIConversation(png, "http://llm/v1", None, None, text_hint=False)
    assert converse(conv, "extract") == [""]
    body = json.loads(requests[0].content)
    assert "Authorization" not in requests[0].headers
    assert not {"model", "chat_template_kwargs", "response_format"} & body.keys()
    assert len(body["messages"][0]["content"]) == 2  # image + instructions, no text hint
    assert conv.usage == {"prompt_tokens": 0, "completion_tokens": 0}


def test_openai_without_any_document_text(monkeypatch, png):
    with_text(monkeypatch, None)
    fake_server(monkeypatch, chat("ok"))
    conv = OpenAIConversation(png, "http://llm/v1", None, None)
    assert conv.document_hint == "The invoice is attached as image(s), one per page."
    converse(conv, "extract")


def test_openai_connection_error(monkeypatch, png):
    fake_server(monkeypatch, httpx.ConnectError("refused"))
    conv = OpenAIConversation(png, "http://llm/v1", None, None, text_hint=False)
    with pytest.raises(BackendError, match="failed"):
        converse(conv, "extract")


def test_openai_http_error_status(monkeypatch, png):
    fake_server(monkeypatch, httpx.Response(401, text="Invalid API Key"))
    conv = OpenAIConversation(png, "http://llm/v1", None, None, text_hint=False)
    with pytest.raises(BackendError, match="401: Invalid API Key"):
        converse(conv, "extract")


def test_openai_running_out_of_tokens(monkeypatch, png):
    fake_server(monkeypatch, chat("", finish_reason="length", reasoning="x" * 50))
    conv = OpenAIConversation(png, "http://llm/v1", None, None, text_hint=False, max_tokens=64)
    with pytest.raises(BackendError, match=r"max_tokens \(64\).*50 chars of reasoning, 0 chars"):
        converse(conv, "extract")


# --- API key lookup -------------------------------------------------------------------


def test_api_key_precedence(monkeypatch, tmp_path):
    key_file = tmp_path / "key"
    key_file.write_text("from-file\n")
    monkeypatch.setenv("LEDGER_AI_OPENAI_API_KEY", "from-env")
    assert read_api_key("direct", str(key_file)) == "direct"
    assert read_api_key(None, str(key_file)) == "from-file"
    assert read_api_key(None, None) == "from-env"
    monkeypatch.delenv("LEDGER_AI_OPENAI_API_KEY")
    assert read_api_key(None, None) is None


# --- failure handling -----------------------------------------------------------------


def test_failed_acp_start_closes_the_agent(monkeypatch, png):
    state = {"closed": False}

    class FailingConnection:
        async def initialize(self, **kwargs):
            raise RuntimeError("handshake failed")

    @asynccontextmanager
    async def spawn(client, command, cwd):
        try:
            yield FailingConnection(), None
        finally:
            state["closed"] = True

    monkeypatch.setattr(backends, "spawn_agent_process", spawn)

    async def go():
        with pytest.raises(RuntimeError):
            await AcpConversation(png, "agent").start()
        # Check while the event loop is still running: asyncio.run() would clean up
        # leftover generators on exit and hide the leak.
        return state["closed"]

    assert asyncio.run(go())


@pytest.mark.parametrize(
    "response",
    [httpx.Response(200, text="<html>proxy error</html>"), httpx.Response(200, json={"error": "overloaded"})],
    ids=["not-json", "no-choices"],
)
def test_unexpected_server_response(monkeypatch, png, response):
    fake_server(monkeypatch, response)
    conv = OpenAIConversation(png, "http://llm/v1", None, None, text_hint=False)
    with pytest.raises(BackendError):
        converse(conv, "extract")
