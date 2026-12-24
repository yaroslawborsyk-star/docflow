"""Telegram notifications through the Bot API."""

from __future__ import annotations

import logging
import re
from html import escape

import httpx

from docflow.schema import Record, Status
from docflow.sinks.base import PermanentError, TransientError, is_retryable_status
from docflow.text import amount, printable

_TOKEN_IN_URL = re.compile(r"/bot[^/\s\"']+")
_HEADINGS = {
    Status.ACCEPTED: "✅ Документ прийнято",
    Status.REVIEW: "⚠️ Потрібна перевірка",
    Status.REJECTED: "⛔ Документ відхилено",
    Status.FAILED: "❌ Помилка обробки",
}
_MAX_ISSUES = 10


class _RedactToken(logging.Filter):
    """httpx logs every request URL at INFO, and the Bot API puts the token in the URL."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "/bot" in message:
            record.msg, record.args = _TOKEN_IN_URL.sub("/bot<redacted>", message), ()
        return True


logging.getLogger("httpx").addFilter(_RedactToken())


class TelegramNotifier:
    name = "telegram"
    notifies = True

    def __init__(self, token: str, chat_id: str | int, client: httpx.Client | None = None) -> None:
        self._token = token
        self.chat_id = chat_id
        self._client = client or httpx.Client(timeout=15)

    def deliver(self, record: Record) -> None:
        # sendMessage has no idempotency key: a crash between sending and recording
        # the delivery repeats the message (at-least-once).
        self._send(_message(record))

    def _send(self, html: str) -> None:
        failure: str | None = None
        try:
            response = self._client.post(
                f"https://api.telegram.org/bot{self._token}/sendMessage",
                json={"chat_id": self.chat_id, "text": html, "parse_mode": "HTML"},
            )
        except httpx.TransportError as e:
            failure, error = type(e).__name__, TransientError
        except Exception as e:
            failure, error = type(e).__name__, PermanentError
        # Raised outside the except block so the httpx exception (which carries
        # the URL with the token) is not chained to ours.
        if failure:
            raise error(f"Запит до Telegram не вдався: {failure}")

        try:
            body = response.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        status = response.status_code
        if response.is_success and body.get("ok"):
            return
        description = str(body.get("description", ""))
        if self._token:
            description = description.replace(self._token, "<redacted>")
        message = f"Telegram відповів помилкою {status}: {description}"
        if not is_retryable_status(status):
            raise PermanentError(message)
        after = (body.get("parameters") or {}).get("retry_after")
        after = after or response.headers.get("Retry-After")
        try:
            retry_after = float(after) if after is not None else None
        except ValueError:
            retry_after = None
        raise TransientError(message, retry_after)


def _short(text: str, limit: int = 200) -> str:
    text = printable(text)
    return escape(text if len(text) <= limit else text[: limit - 1] + "…", quote=False)


def _message(record: Record) -> str:
    d = record.document
    total = "—"
    if d and d.total is not None:
        total = f"{amount(d.total)} {d.currency or ''}"
    lines = [
        f"<b>{_HEADINGS[record.status]}</b>",
        f"Файл: {_short(record.filename)}",
        f"Постачальник: {_short((d and d.supplier_name) or '—')}",
        f"Номер: {_short((d and d.number) or '—')}",
        f"Сума: {_short(total.strip())}",
    ]
    if record.status is not Status.ACCEPTED and record.issues:
        lines.append("Зауваження:")
        lines += [f"• {_short(i.message)}" for i in record.issues[:_MAX_ISSUES]]
        if len(record.issues) > _MAX_ISSUES:
            lines.append(f"…і ще {len(record.issues) - _MAX_ISSUES}")
    if record.status is Status.REVIEW:
        lines.append(f"<code>docflow review show {_short(record.doc_id[:12])}</code>")
    return "\n".join(lines)
