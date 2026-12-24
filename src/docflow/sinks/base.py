"""Sink contract and the row layout shared by the spreadsheet sinks."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Protocol

from docflow.errors import PermanentError, TransientError  # noqa: F401  (part of the contract)
from docflow.schema import DocType, Record, Status
from docflow.text import printable

Cell = str | int | float | date | None

DOC_SHEET = "Документи"
ITEM_SHEET = "Позиції"
DOC_HEADERS = [
    "ID", "Файл", "Статус", "Тип", "Номер", "Дата", "Строк оплати", "Постачальник",
    "Код постачальника", "IBAN", "Покупець", "Код покупця", "Валюта", "Без ПДВ",
    "Ставка ПДВ", "ПДВ", "Разом", "Позицій", "Зауваження", "Екстрактор", "Секунд",
]
# The status is last: tables made before it existed only need one more column.
ITEM_HEADERS = ["ID", "№", "Найменування", "Од.", "К-сть", "Ціна", "Сума", "Статус"]

STATUS_LABELS = {
    Status.ACCEPTED: "Прийнято",
    Status.REVIEW: "На перевірці",
    Status.REJECTED: "Відхилено",
    Status.FAILED: "Помилка",
}
TYPE_LABELS = {
    DocType.INVOICE: "Рахунок",
    DocType.DELIVERY_NOTE: "Накладна",
    DocType.OTHER: "Інше",
}

_MAX_CELL = 32767  # the Excel limit
RETRYABLE_STATUSES = frozenset({408, 429})


class Sink(Protocol):
    """Delivery must be idempotent; failures raise TransientError or PermanentError.

    Optional: `deliver_many(records)`, all or nothing, when a batch is cheaper;
    `notifies = True` for a message stream, which is never re-sent as history by default.
    """

    name: str

    def deliver(self, record: Record) -> None: ...


def is_retryable_status(status: int) -> bool:
    return status in RETRYABLE_STATUSES or status >= 500


def _cell(value: str | Decimal | date | int | None) -> Cell:
    if isinstance(value, str):
        return printable(value)[:_MAX_CELL] or None
    if isinstance(value, Decimal):
        return float(value)
    return value


def document_row(record: Record) -> list[Cell]:
    d = record.document
    fields: list = [None] * 14 if d is None else [
        TYPE_LABELS[d.doc_type], d.number, d.issue_date, d.due_date, d.supplier_name,
        d.supplier_code, d.supplier_iban, d.buyer_name, d.buyer_code, d.currency,
        d.subtotal, d.vat_rate, d.vat_amount, d.total,
    ]
    values = [
        record.doc_id, record.filename, STATUS_LABELS[record.status], *fields,
        None if d is None else len(d.items),
        ". ".join(i.message.rstrip(".") for i in record.issues),
        record.extractor, round(float(record.seconds), 2),
    ]
    return [_cell(v) for v in values]


def item_rows(record: Record) -> list[list[Cell]]:
    items = record.document.items if record.document else []
    return [
        [
            _cell(v)
            for v in (
                record.doc_id, n, i.name, i.unit, i.quantity, i.unit_price, i.amount, STATUS_LABELS[record.status],
            )
        ]
        for n, i in enumerate(items, 1)
    ]
