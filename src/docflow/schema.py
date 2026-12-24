"""Data contract shared by extraction, validation, sinks and evaluation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    WithJsonSchema,
)


def _to_decimal(value: Any) -> Any:
    # Floats go through str() so 0.1 stays 0.1 instead of its binary expansion.
    return Decimal(str(value)) if isinstance(value, (int, float)) else value


# A plain JSON number on the wire, an exact Decimal in Python.
Number = Annotated[
    Decimal,
    BeforeValidator(_to_decimal),
    PlainSerializer(float, return_type=float, when_used="json"),
    WithJsonSchema({"type": "number"}),
]


class DocType(StrEnum):
    INVOICE = "invoice"  # рахунок-фактура / рахунок на оплату
    DELIVERY_NOTE = "delivery_note"  # видаткова накладна
    OTHER = "other"


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Item name exactly as printed")
    unit: str | None = Field(description="Unit of measure as printed, e.g. шт, кг, год")
    quantity: Number | None
    unit_price: Number | None = Field(description="Price per unit without VAT")
    amount: Number | None = Field(description="Line amount without VAT, as printed")


class Document(BaseModel):
    """What is printed on the page. Never corrected, never computed."""

    model_config = ConfigDict(extra="forbid")

    doc_type: DocType = Field(
        description="invoice = рахунок; delivery_note = видаткова накладна; other = anything else"
    )
    number: str | None = Field(description="Document number without the № sign")
    issue_date: date | None = Field(description="Document date")
    due_date: date | None = Field(description="Payment deadline, if printed")
    supplier_name: str | None = Field(description="Постачальник / Продавець, with legal form")
    supplier_code: str | None = Field(description="Supplier ЄДРПОУ (8 digits) or РНОКПП (10 digits)")
    supplier_iban: str | None = Field(description="Supplier IBAN without spaces")
    buyer_name: str | None = Field(description="Покупець / Платник / Одержувач, with legal form")
    buyer_code: str | None = Field(description="Buyer ЄДРПОУ (8 digits) or РНОКПП (10 digits)")
    currency: str | None = Field(description="ISO 4217 code; UAH for грн / ₴")
    items: list[LineItem]
    subtotal: Number | None = Field(description="Total without VAT")
    vat_rate: Number | None = Field(description="VAT rate in percent, 0 if printed as без ПДВ")
    vat_amount: Number | None = Field(description="VAT amount, 0 if printed as без ПДВ")
    total: Number | None = Field(description="Grand total to pay, including VAT")


# What people see instead of field names.
FIELD_LABELS = {
    "doc_type": "Тип документа", "number": "Номер", "issue_date": "Дата", "due_date": "Строк оплати",
    "supplier_name": "Постачальник", "supplier_code": "Код постачальника", "supplier_iban": "IBAN постачальника",
    "buyer_name": "Покупець", "buyer_code": "Код покупця", "currency": "Валюта", "items": "Позиції",
    "subtotal": "Сума без ПДВ", "vat_rate": "Ставка ПДВ", "vat_amount": "Сума ПДВ", "total": "Разом",
}  # fmt: skip


class IssueCode(StrEnum):
    MISSING_FIELD = "missing_field"
    LINE_AMOUNT_MISMATCH = "line_amount_mismatch"  # quantity * price != amount
    ITEMS_SUM_MISMATCH = "items_sum_mismatch"  # sum(items) != subtotal
    VAT_MISMATCH = "vat_mismatch"  # subtotal * rate != vat_amount
    TOTAL_MISMATCH = "total_mismatch"  # subtotal + vat != total
    BAD_DATE = "bad_date"  # in the future or too old
    DATE_ORDER = "date_order"  # due date before issue date
    BAD_CODE = "bad_code"  # ЄДРПОУ / РНОКПП checksum
    BAD_IBAN = "bad_iban"
    DUPLICATE = "duplicate"  # same supplier and number, or another set of matching fields: see validate.py
    BAD_AMOUNT = "bad_amount"  # zero or negative quantity, price or total
    BAD_CURRENCY = "bad_currency"
    BAD_VAT_RATE = "bad_vat_rate"  # not a rate used in Ukraine
    SAME_PARTIES = "same_parties"  # supplier and buyer have the same code
    UNSUPPORTED_TYPE = "unsupported_type"
    NOT_IN_TEXT = "not_in_text"  # the extracted value is not what the recognised text says
    MISPLACED = "misplaced"  # printed, but it is another field: the buyer's IBAN, a swapped row
    NOT_EXTRACTED = "not_extracted"  # printed on the page, but the field is empty
    SUSPECT_LETTERS = "suspect_letters"  # letters no Ukrainian document has, or і read as и everywhere
    LOW_OCR_CONFIDENCE = "low_ocr_confidence"
    EXTRACTION_FAILED = "extraction_failed"


class Issue(BaseModel):
    code: IssueCode
    message: str
    field: str | None = None


class Status(StrEnum):
    ACCEPTED = "accepted"
    REVIEW = "review"
    REJECTED = "rejected"
    FAILED = "failed"  # transient error, retried on the next run


# A human may decide about these; a failed document may never get its next run if the file is gone.
UNDECIDED = (Status.REVIEW, Status.FAILED)


class Record(BaseModel):
    """One processed file: the unit that is stored, exported and announced."""

    doc_id: str  # sha256 of the file bytes
    filename: str
    status: Status
    document: Document | None = None
    issues: list[Issue] = Field(default_factory=list)
    extractor: str = ""
    seconds: float = 0.0
    cost_usd: float | None = None
    approved: bool = False  # a human took the decision, rules no longer apply
