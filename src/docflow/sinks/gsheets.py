"""Google Sheets sink (gspread, which talks HTTP through requests + google-auth)."""

from __future__ import annotations

import os
from datetime import date

import gspread
import requests
from google.auth import exceptions as auth_errors
from gspread.utils import ValueInputOption, ValueRenderOption

from docflow.schema import Record
from docflow.sinks.base import (
    DOC_HEADERS,
    DOC_SHEET,
    ITEM_HEADERS,
    ITEM_SHEET,
    Cell,
    PermanentError,
    TransientError,
    document_row,
    is_retryable_status,
    item_rows,
)

# RAW stores strings verbatim, so "=..." from a document never becomes a formula
# and codes keep their leading zeros. Do not switch to USER_ENTERED.
_RAW = ValueInputOption.raw


class GoogleSheetsSink:
    name = "gsheets"

    def __init__(
        self,
        spreadsheet_id: str,
        credentials_path: str | os.PathLike[str],
        client: gspread.Client | None = None,
    ) -> None:
        self.spreadsheet_id = spreadsheet_id
        self.credentials_path = credentials_path
        self._client = client
        self._book: gspread.Spreadsheet | None = None
        self._sheets: dict[str, gspread.Worksheet] = {}

    def deliver(self, record: Record) -> None:
        try:
            # Items first: a visible document row then implies its items are in.
            self._replace_items(record.doc_id, [_wire(r) for r in item_rows(record)])
            self._upsert_document(record.doc_id, _wire(document_row(record)))
        except Exception as e:
            raise _map_error(e) from e

    def _open(self) -> gspread.Spreadsheet:
        if self._book is None:
            if self._client is None:
                self._client = gspread.service_account(filename=self.credentials_path)
                self._client.set_timeout(30)
            self._book = self._client.open_by_key(self.spreadsheet_id)
        return self._book

    def _sheet(self, title: str, headers: list[str]) -> gspread.Worksheet:
        if title in self._sheets:
            return self._sheets[title]
        book = self._open()
        try:
            sheet = book.worksheet(title)
        except gspread.WorksheetNotFound:
            sheet = book.add_worksheet(title, rows=1000, cols=len(headers))
        header = sheet.row_values(1)
        if not header:
            sheet.update([headers], "A1", value_input_option=_RAW)
            sheet.freeze(rows=1)
            sheet.format("1:1", {"textFormat": {"bold": True}})
        elif title == ITEM_SHEET and header == headers[:-1]:
            self._add_item_status(sheet)
        elif header != headers:
            raise PermanentError(f"Google Sheets: на аркуші «{title}» неочікувані заголовки стовпців")
        self._sheets[title] = sheet
        return sheet

    def _add_item_status(self, sheet: gspread.Worksheet) -> None:
        """A table made before the status column: add it, filled in from the documents sheet."""
        documents = self._sheet(DOC_SHEET, DOC_HEADERS).get_all_values()
        statuses = {row[0]: row[DOC_HEADERS.index("Статус")] for row in documents[1:]}
        column = [[ITEM_HEADERS[-1]], *([statuses.get(doc_id, "")] for doc_id in sheet.col_values(1)[1:])]
        if sheet.col_count < len(ITEM_HEADERS):
            sheet.resize(cols=len(ITEM_HEADERS))
        sheet.update(column, gspread.utils.rowcol_to_a1(1, len(ITEM_HEADERS)), value_input_option=_RAW)

    def _upsert_document(self, doc_id: str, row: list) -> None:
        sheet = self._sheet(DOC_SHEET, DOC_HEADERS)
        ids = sheet.col_values(1)
        if doc_id in ids:
            sheet.update([row], f"A{ids.index(doc_id) + 1}", value_input_option=_RAW)
        else:
            sheet.append_rows([row], value_input_option=_RAW, table_range="A1")

    def _replace_items(self, doc_id: str, new: list[list]) -> None:
        sheet = self._sheet(ITEM_SHEET, ITEM_HEADERS)
        values = sheet.get_all_values(value_render_option=ValueRenderOption.unformatted)
        start = next((i for i, r in enumerate(values) if r and r[0] == doc_id), None)
        if start is None:
            if new:
                sheet.append_rows(new, value_input_option=_RAW, table_range="A1")
            return
        # Rewrite the tail in one call (atomic): other documents' rows, then ours,
        # then blanks over whatever is left when the item count shrinks.
        tail = values[start:]
        block = [r for r in tail if r[0] != doc_id] + new
        block += [[""] * len(ITEM_HEADERS)] * (len(tail) - len(block))
        end = start + len(block)
        if end > len(values):
            # The cached row_count goes stale after appends; resizing from it could cut data.
            fresh = self._open().worksheet(ITEM_SHEET)
            if end > fresh.row_count:
                fresh.resize(rows=end)
        sheet.update(block, f"A{start + 1}", value_input_option=_RAW)


def _wire(row: list[Cell]) -> list:
    return ["" if v is None else v.isoformat() if isinstance(v, date) else v for v in row]


def _map_error(e: Exception) -> Exception:
    if isinstance(e, (TransientError, PermanentError)):
        return e
    # open_by_key turns a 403 into PermissionError with the APIError as its cause.
    api = e if isinstance(e, gspread.exceptions.APIError) else e.__cause__
    if isinstance(api, gspread.exceptions.APIError):
        status = api.response.status_code
        message = f"Google Sheets відповів помилкою {status}: {api.error.get('message', '')}"
        if is_retryable_status(status) or (status == 403 and "rate limit" in message.lower()):
            after = api.response.headers.get("Retry-After", "")
            return TransientError(message, float(after) if after.isdigit() else None)
        return PermanentError(message)
    message = f"Google Sheets недоступний або налаштований неправильно: {type(e).__name__}: {e}"
    network = (
        requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError,
        auth_errors.TransportError, ConnectionError, TimeoutError,
    )
    if isinstance(e, network) or (isinstance(e, auth_errors.RefreshError) and e.retryable):
        return TransientError(message)
    return PermanentError(message)
