"""Local XLSX sink."""

from __future__ import annotations

import fcntl
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from docflow.schema import Record, Status
from docflow.sinks.base import (
    DOC_HEADERS,
    DOC_SHEET,
    ITEM_HEADERS,
    ITEM_SHEET,
    STATUS_LABELS,
    Cell,
    PermanentError,
    TransientError,
    document_row,
    item_rows,
)

_MONEY = {"Без ПДВ", "ПДВ", "Разом", "Ціна", "Сума"}
_WIDTHS = {
    "ID": 18, "Файл": 28, "Постачальник": 34, "Покупець": 34, "IBAN": 32,
    "Найменування": 48, "Зауваження": 60,
}
_REVIEW_FILL = PatternFill("solid", fgColor="FFF2CC")


class ExcelSink:
    name = "excel"

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)

    def deliver(self, record: Record) -> None:
        self.deliver_many([record])

    def deliver_many(self, records: list[Record]) -> None:
        """One load and one save for the whole batch: either every record is written or none."""
        if not records:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock():
                self._upsert(records)
        except PermanentError:
            raise
        except OSError as e:  # file held open elsewhere, disk full, ...
            raise TransientError(f"не вдалося записати {self.path.name}: {e}") from e
        except Exception as e:
            raise PermanentError(f"не вдалося оновити {self.path.name}: {e}") from e

    @contextmanager
    def _lock(self) -> Iterator[None]:
        # Read-modify-write: parallel workers would otherwise drop each other's rows.
        with open(self.path.with_name(self.path.name + ".lock"), "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def _upsert(self, records: list[Record]) -> None:
        if self.path.exists():
            book = load_workbook(self.path)
        else:
            book = Workbook()
            book.remove(book.active)
        statuses: dict[Cell, Cell] = {}
        for position, (title, headers, rows_of) in enumerate((
            (DOC_SHEET, DOC_HEADERS, lambda record: [document_row(record)]),
            (ITEM_SHEET, ITEM_HEADERS, item_rows),
        )):
            rows: list[list[Cell]] = []
            if title in book.sheetnames:
                header, *rows = [list(r) for r in book[title].iter_rows(values_only=True)]
                if title == ITEM_SHEET and header == headers[:-1]:  # a file made before the status column
                    rows = [[*row, statuses.get(row[0])] for row in rows]
                elif header != headers:
                    raise PermanentError(f"неочікувані заголовки на аркуші «{title}»")
                position = book.sheetnames.index(title)
                book.remove(book[title])
            for record in records:
                at = next((i for i, r in enumerate(rows) if r[0] == record.doc_id), len(rows))
                rows = [r for r in rows if r[0] != record.doc_id]
                rows[at:at] = rows_of(record)
            if title == DOC_SHEET:
                statuses = {row[0]: row[headers.index("Статус")] for row in rows}
            _write_sheet(book.create_sheet(title, position), headers, rows)
        self._save(book)

    def _save(self, book: Workbook) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".", suffix=".xlsx")
        os.close(fd)
        try:
            book.save(tmp)
            os.chmod(tmp, 0o644)
            os.replace(tmp, self.path)
        finally:
            Path(tmp).unlink(missing_ok=True)


def _write_sheet(sheet: Worksheet, headers: list[str], rows: list[list[Cell]]) -> None:
    sheet.append(headers)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    status_col = headers.index("Статус") if "Статус" in headers else None
    for r, row in enumerate(rows, 2):
        review = status_col is not None and row[status_col] == STATUS_LABELS[Status.REVIEW]
        for c, (header, value) in enumerate(zip(headers, row), 1):
            if isinstance(value, datetime):  # openpyxl reads dates back as datetimes
                value = value.date()
            cell = sheet.cell(r, c, value)
            if isinstance(value, str):
                # Force a literal string: "=..." must never be stored as a formula.
                cell.data_type = "s"
                cell.number_format = "@"
                if value.startswith(("=", "+", "-", "@")):
                    cell.quotePrefix = True
            elif isinstance(value, date):
                cell.number_format = "DD.MM.YYYY"
            elif header in _MONEY:
                cell.number_format = "#,##0.00"
            if review:
                cell.fill = _REVIEW_FILL
    for c, header in enumerate(headers, 1):
        sheet.column_dimensions[get_column_letter(c)].width = _WIDTHS.get(header, 15)
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
