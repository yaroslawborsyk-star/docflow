"""Business rules. Every failed rule sends the document to manual review."""

from __future__ import annotations

import re
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from .checksums import valid_iban_ua, valid_tax_code
from .schema import FIELD_LABELS, DocType, Document, Issue, IssueCode
from .text import amount

CENT = Decimal("0.01")
MAX_AGE = timedelta(days=3 * 366)
VAT_RATES = (0, 7, 14, 20)
# Currencies a Ukrainian company realistically sees. Anything else is more likely a misread.
CURRENCIES = {
    "UAH", "USD", "EUR", "GBP", "PLN", "CHF", "CZK", "HUF", "RON", "BGN", "MDL", "GEL", "TRY",
    "SEK", "NOK", "DKK", "CAD", "AUD", "JPY", "CNY", "KRW", "INR", "ILS", "AED", "KZT",
}  # fmt: skip
REQUIRED = (
    "number", "issue_date", "supplier_name", "supplier_code", "buyer_name",
    "currency", "subtotal", "vat_rate", "vat_amount", "total",
)  # fmt: skip


_ONLY_LEGAL_FORM = re.compile(
    r"\W*(ТОВ|ТДВ|ПП|ФОП|АТ|ПАТ|ПрАТ|ДП|КП|СП|ОСББ|фізична особа[ -]*підприємець|приватне підприємство"
    r"|товариство з (обмеженою|додатковою) відповідальністю|(приватне |публічне )?акціонерне товариство)\W*",
    re.IGNORECASE,
)
# Greek letters and ы, э, ъ, ё: OCR and small models put them in place of Ukrainian ones.
_STRANGE = re.compile(r"[\u0370-\u03ffыэъё]", re.IGNORECASE)


_GREEK_LOOKALIKES = "ΑΒΓΕΖΗΙΪΚΜΟΠΡΤΥΦΧαγεικορπτυφχϊ"


def _describe(letters: list[str]) -> str:
    greek = [f"«{x}»" for x in dict.fromkeys(letters) if x in _GREEK_LOOKALIKES]
    other = [f"«{x}»" for x in dict.fromkeys(letters) if x not in _GREEK_LOOKALIKES]
    parts = []
    if greek:
        which = "грецька" if len(greek) == 1 else "грецькі"
        parts.append(f"схожі на українські, але чужі літери ({which} {', '.join(greek)})")
    if other:
        parts.append(f"літери, яких немає в українській абетці: {', '.join(other)}")
    return ", а також ".join(parts)


def cents(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def validate(doc: Document, today: date | None = None) -> list[Issue]:
    today = today or date.today()
    issues: list[Issue] = []

    def add(code: IssueCode, message: str, field: str | None = None) -> None:
        issues.append(Issue(code=code, message=message, field=field))

    if doc.doc_type is DocType.OTHER:
        add(IssueCode.UNSUPPORTED_TYPE, "Не вдалося розпізнати як рахунок або накладну", "doc_type")
        return issues

    for name in REQUIRED:
        if getattr(doc, name) in (None, ""):
            add(IssueCode.MISSING_FIELD, f"Не заповнено поле «{FIELD_LABELS[name]}» ({name})", name)
    for name in ("supplier_name", "buyer_name"):
        if _ONLY_LEGAL_FORM.fullmatch(getattr(doc, name) or ""):
            add(IssueCode.MISSING_FIELD, f"«{FIELD_LABELS[name]}»: є лише форма власності, немає назви", name)
    if not doc.items:
        add(IssueCode.MISSING_FIELD, "Немає жодної позиції", "items")

    # A primary document must state the unit. All rows without one: the table has no such column.
    has_units = any(item.unit for item in doc.items)
    for i, item in enumerate(doc.items):
        field = f"items[{i}]"
        if has_units and not item.unit:
            add(IssueCode.MISSING_FIELD, f"Рядок {i + 1}: немає одиниці виміру", field)
        if None in (item.quantity, item.unit_price, item.amount):
            add(IssueCode.MISSING_FIELD, f"Рядок {i + 1}: немає кількості, ціни або суми", field)
            continue
        if min(item.quantity, item.unit_price, item.amount) <= 0:
            add(IssueCode.BAD_AMOUNT, f"Рядок {i + 1}: кількість, ціна й сума мають бути більші за нуль", field)
        expected = cents(item.quantity * item.unit_price)
        if abs(expected - item.amount) > CENT:
            add(
                IssueCode.LINE_AMOUNT_MISMATCH,
                f"Рядок {i + 1}: {amount(item.quantity, 0)} × {amount(item.unit_price)} = {amount(expected)}, "
                f"вказано {amount(item.amount)}",
                field,
            )

    texts = [(f"«{FIELD_LABELS[n]}»", n, getattr(doc, n)) for n in ("number", "supplier_name", "buyer_name")]
    texts += [(f"Рядок {i + 1}", f"items[{i}]", item.name) for i, item in enumerate(doc.items)]
    for where, field, text in texts:
        if strange := _STRANGE.findall(text or ""):
            add(IssueCode.SUSPECT_LETTERS, f"{where}: {_describe(strange)}", field)

    for name in ("subtotal", "total"):
        value = getattr(doc, name)
        if value is not None and value <= 0:
            add(IssueCode.BAD_AMOUNT, f"«{FIELD_LABELS[name]}» має бути більше за нуль, вказано {amount(value)}", name)
    if doc.currency and doc.currency not in CURRENCIES:
        add(IssueCode.BAD_CURRENCY, f"Невідома валюта {doc.currency}", "currency")
    if doc.vat_rate is not None and doc.vat_rate not in VAT_RATES:
        rates = ", ".join(map(str, VAT_RATES))
        rate = amount(doc.vat_rate, 0)
        add(IssueCode.BAD_VAT_RATE, f"Ставки ПДВ {rate}% в Україні немає (діють {rates})", "vat_rate")

    amounts = [i.amount for i in doc.items]
    if amounts and None not in amounts and doc.subtotal is not None:
        # Each printed line is rounded separately, so allow one cent per line.
        if abs(sum(amounts) - doc.subtotal) > CENT * len(amounts):
            add(
                IssueCode.ITEMS_SUM_MISMATCH,
                f"Сума рядків {amount(sum(amounts))}, вказано {amount(doc.subtotal)}",
                "subtotal",
            )
    if None not in (doc.subtotal, doc.vat_rate, doc.vat_amount):
        expected = cents(doc.subtotal * doc.vat_rate / 100)
        if abs(expected - doc.vat_amount) > CENT * max(1, len(amounts)):
            add(
                IssueCode.VAT_MISMATCH,
                f"ПДВ має бути {amount(expected)}, вказано {amount(doc.vat_amount)}",
                "vat_amount",
            )
    if None not in (doc.subtotal, doc.vat_amount, doc.total):
        expected = doc.subtotal + doc.vat_amount
        if abs(expected - doc.total) > CENT:
            add(IssueCode.TOTAL_MISMATCH, f"Разом має бути {amount(expected)}, вказано {amount(doc.total)}", "total")

    if doc.issue_date:
        # One day of slack for time zones.
        if doc.issue_date > today + timedelta(days=1):
            add(IssueCode.BAD_DATE, f"Дата {doc.issue_date:%d.%m.%Y} у майбутньому", "issue_date")
        elif doc.issue_date < today - MAX_AGE:
            add(IssueCode.BAD_DATE, f"Дата {doc.issue_date:%d.%m.%Y} надто давня", "issue_date")
        if doc.due_date and doc.due_date < doc.issue_date:
            add(IssueCode.DATE_ORDER, f"Строк оплати {doc.due_date:%d.%m.%Y} раніше дати документа", "due_date")

    for field in ("supplier_code", "buyer_code"):
        code = getattr(doc, field)
        if code and not valid_tax_code(code):
            add(IssueCode.BAD_CODE, f"Код {code} не проходить контрольну суму", field)
    if doc.supplier_code and doc.supplier_code == doc.buyer_code:
        add(IssueCode.SAME_PARTIES, f"У постачальника й покупця однаковий код {doc.buyer_code}", "buyer_code")
    if doc.supplier_iban and not valid_iban_ua(doc.supplier_iban):
        add(IssueCode.BAD_IBAN, f"IBAN {doc.supplier_iban} не проходить контрольну суму", "supplier_iban")
    return issues


def dedup_key(doc: Document) -> str | None:
    """Identity of the business document, independent of the file it came in."""
    supplier = _supplier(doc)
    number = _squash(doc.number or "")
    if not supplier or not number or doc.doc_type is DocType.OTHER:
        return None
    # Numbering usually restarts every year.
    year = doc.issue_date.year if doc.issue_date else "?"
    return f"{doc.doc_type}|{supplier}|{number}|{year}"


def similar_key(doc: Document) -> str | None:
    """Catches a copy whose number was misread: same supplier, type, date and total."""
    supplier = _supplier(doc)
    if not supplier or not doc.issue_date or doc.total is None or doc.doc_type is DocType.OTHER:
        return None
    return f"{doc.doc_type}|{supplier}|{doc.issue_date}|{doc.total:.2f}"


def buyer_key(doc: Document) -> str | None:
    """Catches a copy whose supplier code was misread: same buyer, type, number, date and total."""
    buyer = doc.buyer_code or _squash(doc.buyer_name or "")
    number = _squash(doc.number or "")
    if not buyer or not number or not doc.issue_date or doc.total is None or doc.doc_type is DocType.OTHER:
        return None
    return f"{doc.doc_type}|{buyer}|{number}|{doc.issue_date}|{doc.total:.2f}"


def _supplier(doc: Document) -> str:
    return doc.supplier_code or _squash(doc.supplier_name or "")


# Cyrillic letters that OCR and typists mix up with Latin ones.
_LOOKALIKES = str.maketrans("АВЕІКМНОРСТХ", "ABEIKMHOPCTX")


def _squash(text: str) -> str:
    return re.sub(r"[^\w]", "", text).upper().translate(_LOOKALIKES)
