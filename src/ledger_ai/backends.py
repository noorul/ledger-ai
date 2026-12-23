"""Model backends. Each one is a conversation: send a message, get the reply text.

- `acp`: Claude Code over the Agent Client Protocol (`claude-agent-acp`). Uses
  whatever Claude Code is logged in with, including a Claude subscription. The
  agent opens the invoice itself with its read-only Read tool.
- `openai`: any OpenAI-compatible chat endpoint with vision, e.g. a local
  llama.cpp `llama-server` started by Unsloth Studio. The invoice is attached
  as images (PDF pages are rendered first).
"""

import base64
import io
import os
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Protocol, cast

import httpx
from acp import PROTOCOL_VERSION, Client, spawn_agent_process
from acp.schema import (
    AllowedOutcome,
    ClientCapabilities,
    DeniedOutcome,
    Implementation,
    PermissionOption,
    RequestPermissionResponse,
    TextContentBlock,
    ToolCallUpdate,
)

from ledger_ai.ocr import DEFAULT_ENGINE, get_engine
from ledger_ai.textlayer import document_text, render_scale

IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
SUPPORTED_SUFFIXES = {".pdf", *IMAGE_TYPES}


class BackendError(Exception):
    pass


class Conversation(Protocol):
    # How the first message should tell the model where the invoice is.
    document_hint: str

    async def send(self, text: str) -> str: ...

    async def aclose(self) -> None: ...


# --- ACP ---------------------------------------------------------------------


class _ReadOnlyClient:
    """ACP client side: collects the agent's reply and allows only read-only tools."""

    def __init__(self) -> None:
        self.chunks: list[str] = []

    async def request_permission(
        self, session_id: str, tool_call: ToolCallUpdate, options: list[PermissionOption], **kwargs: Any
    ) -> RequestPermissionResponse:
        wanted = "allow_once" if tool_call.kind == "read" else "reject_once"
        for option in options:
            if option.kind == wanted:
                return RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id=option.option_id))
        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        if type(update).__name__ == "AgentMessageChunk" and update.content.type == "text":
            self.chunks.append(update.content.text)

    def on_connect(self, conn: Any) -> None:
        pass

    def take_reply(self) -> str:
        reply, self.chunks = "".join(self.chunks), []
        return reply


class AcpConversation:
    def __init__(self, path: Path, command: str) -> None:
        self.document_hint = (
            f"Read the invoice at {path} with your Read tool. Do not use any other tool and do not modify any files."
        )
        self._path = path
        self._command = command
        self._stack = AsyncExitStack()
        self._client = _ReadOnlyClient()

    async def start(self) -> "AcpConversation":
        cwd = self._path.parent
        # We implement only the client methods the agent uses: we advertise no
        # file-system or terminal capabilities, so it never calls the others.
        client = cast(Client, self._client)
        try:
            self._conn, _process = await self._stack.enter_async_context(
                spawn_agent_process(client, self._command, cwd=cwd)
            )
        except FileNotFoundError as e:
            raise BackendError(f"ACP agent {self._command!r} not found; install it or pass --acp-agent") from e
        try:
            await self._conn.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=ClientCapabilities(),
                client_info=Implementation(name="ledger-ai", version="0.1.0"),
            )
            session = await self._conn.new_session(cwd=str(cwd), mcp_servers=[])
        except BaseException:
            # The caller never gets a conversation to close, so stop the agent here.
            await self._stack.aclose()
            raise
        self._session_id = session.session_id
        return self

    async def send(self, text: str) -> str:
        response = await self._conn.prompt(
            session_id=self._session_id, prompt=[TextContentBlock(type="text", text=text)]
        )
        reply = self._client.take_reply()
        if response.stop_reason != "end_turn":
            raise BackendError(f"agent stopped early ({response.stop_reason})")
        return reply

    async def aclose(self) -> None:
        await self._stack.aclose()


# --- OpenAI-compatible -------------------------------------------------------


def _data_url(media_type: str, data: bytes) -> str:
    return f"data:{media_type};base64,{base64.standard_b64encode(data).decode('ascii')}"


def document_images(path: Path, scale: float = 2.0) -> list[str]:
    """The invoice as data-URL images.

    PDF pages are rendered at 72*scale DPI or more: enough to keep the full
    resolution of scanned images on the page (see textlayer.render_scale).
    """
    suffix = path.suffix.lower()
    if suffix in IMAGE_TYPES:
        return [_data_url(IMAGE_TYPES[suffix], path.read_bytes())]

    import pypdfium2

    urls = []
    pdf = pypdfium2.PdfDocument(path)
    try:
        for page in pdf:
            buf = io.BytesIO()
            page.render(scale=render_scale(page, scale)).to_pil().save(buf, format="PNG")
            urls.append(_data_url("image/png", buf.getvalue()))
    finally:
        pdf.close()
    return urls


class OpenAIConversation:
    def __init__(
        self,
        path: Path,
        base_url: str,
        model: str | None,
        api_key: str | None,
        json_schema: dict | None = None,
        max_tokens: int = 32000,
        text_hint: bool = True,
        ocr: str = DEFAULT_ENGINE,
        thinking: bool = True,
        timeout: float = 1800,
    ) -> None:
        self.document_hint = "The invoice is attached as image(s), one per page."
        self._images = document_images(path)
        self._doc_text = document_text(path, get_engine(ocr)) if text_hint else None
        if self._doc_text and self._doc_text.source == "pdf":
            self.document_hint += (
                " The PDF's embedded text is included below; it is exact, so take "
                "numbers from it and use the images for layout."
            )
        elif self._doc_text:
            self.document_hint += (
                " OCR text of the document is included below to help you read it. OCR can "
                "skip lines and misread digits, so check every value against the image; "
                "the image is authoritative."
            )
        self._model = model
        self._json_schema = json_schema
        self._max_tokens = max_tokens
        self._thinking = thinking
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self.reasoning_chars = 0
        self._messages: list[dict] = []
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)

    async def send(self, text: str) -> str:
        if not self._messages:
            content: Any = [{"type": "image_url", "image_url": {"url": url}} for url in self._images]
            content.append({"type": "text", "text": text})
            if self._doc_text:
                label = "PDF text layer" if self._doc_text.source == "pdf" else "OCR text (may contain errors)"
                content.append({"type": "text", "text": f"{label}:\n```\n{self._doc_text.text}\n```"})
        else:
            content = text
        self._messages.append({"role": "user", "content": content})

        body: dict[str, Any] = {"messages": self._messages, "max_tokens": self._max_tokens, "temperature": 0}
        if self._model:
            body["model"] = self._model
        if not self._thinking:
            # Qwen-style chat templates read this to skip the reasoning phase.
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if self._json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "invoice", "schema": self._json_schema},
            }

        try:
            r = await self._http.post("/chat/completions", json=body)
        except httpx.HTTPError as e:
            raise BackendError(f"request to {self._http.base_url} failed: {e!r}") from e
        if r.status_code != 200:
            raise BackendError(f"{self._http.base_url} returned {r.status_code}: {r.text[:500]}")

        try:
            data = r.json()
            choice = data["choices"][0]
            message = choice["message"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise BackendError(f"unexpected response from {self._http.base_url}: {r.text[:500]}") from e
        for key in self.usage:
            self.usage[key] += (data.get("usage") or {}).get(key, 0)
        reply = message.get("content") or ""
        thinking = len(message.get("reasoning_content") or "")
        self.reasoning_chars += thinking
        if choice.get("finish_reason") == "length":
            raise BackendError(
                f"model hit max_tokens ({self._max_tokens}) before finishing; "
                f"{thinking} chars of reasoning, {len(reply)} chars of answer"
            )
        self._messages.append({"role": "assistant", "content": reply})
        return reply

    async def aclose(self) -> None:
        await self._http.aclose()


async def complete_json(
    base_url: str,
    model: str | None,
    api_key: str | None,
    prompt: str,
    schema: dict,
    max_tokens: int = 4000,
    thinking: bool = False,
    http_timeout: float = 600,
) -> str:
    """One text-only chat request whose reply is constrained to `schema`; returns the reply text."""
    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}},
    }
    if model:
        body["model"] = model
    if not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=http_timeout) as http:
        try:
            r = await http.post("/chat/completions", json=body)
        except httpx.HTTPError as e:
            raise BackendError(f"request to {base_url} failed: {e!r}") from e
    if r.status_code != 200:
        raise BackendError(f"{base_url} returned {r.status_code}: {r.text[:500]}")
    try:
        return r.json()["choices"][0]["message"].get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise BackendError(f"unexpected response from {base_url}: {r.text[:500]}") from e


def read_api_key(api_key: str | None, api_key_file: str | None) -> str | None:
    if api_key:
        return api_key
    if api_key_file:
        return Path(api_key_file).expanduser().read_text().strip()
    return os.environ.get("LEDGER_AI_OPENAI_API_KEY")
