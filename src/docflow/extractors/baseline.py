"""Rule-based extraction: free, offline, and the yardstick the LLM has to beat.

Labels are matched on "folded" text, where letters that OCR confuses are equal.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation

from ..reader import Cell, LoadedFile
from ..schema import DocType, Document, LineItem
from . import Extraction

_FOLD = str.maketrans("abceikmhopctxyиїйєґ1", "авсеікмнорстхуіііег" + "і")

_DIGITS = str.maketrans("оoОOбЗ", "000063")


def fold(text: str) -> str:
    return " ".join(text.casefold().translate(_FOLD).split())


def rx(pattern: str) -> re.Pattern[str]:
    """Compile a pattern written in normal Ukrainian so that it matches folded text."""
    return re.compile(pattern.translate(_FOLD))


INVOICE = rx("рахунок[ -]*(фактура|на оплату|на сплату)")
NOTE = rx("накладна")
SUPPLIER = rx("постачальник|продав|виконав")
BUYER = rx("покуп|платник|одержувач|замовник")
CODE_LABEL = rx("код|єдрпоу|рнокпп")
DUE = rx("оплатити|сплатити|термін|строк|оплата до|дійсний до")
NOT_ISSUE = rx("догов|підстав|замовлення")
WORDS = rx("прописом|словами|на суму|найменувань")
COLUMNS = {
    "name": rx("найменув|назва|товар|опис|номенклатур|послуг"),
    "unit": rx("^од|одиниц|вим"),
    "quantity": rx("кільк|к-сть|к-ть"),
    "price": rx("ціна"),
    "amount": rx("сума|вартість"),
}
TOTALS = rx("^(усього|всього|разом|підсум|загальн|пдв|сума|податок|без пдв|до сплати|до оплати|у т)")
MONEY = re.compile(r"\d[\d '’`]*[.,]\d{2}")
NUMERIC = re.compile(r"^[\d '’`.,]+$")
IBAN = re.compile(r"[UЦ][AА]((?: ?[\dOОоo]){27})")
# OCR sees $ in stains, and «євро» is also a kind of socket: both need a number next to them.
# fold() turns the digit 1 into і.
CURRENCIES = {
    "UAH": rx(r"грн|₴|(?<!\w)uah(?!\w)|грив(н|ен)"),
    "USD": rx(r"\$ ?[\dі]|[\dі] ?\$|(?<!\w)usd(?!\w)|долар|дол\. *сша"),
    "EUR": rx(r"€ ?[\dі]|[\dі] ?€|(?<!\w)eur(?!\w)|([\dі]|валюта:?) *євро(?!\w)"),
    "PLN": rx(r"(?<!\w)pln(?!\w)|([\dі]|валюта:?) *злот"),
    "GBP": rx(r"£ ?[\dі]|[\dі] ?£|(?<!\w)gbp(?!\w)"),
}
# Short words give OCR no context, so units come back in Latin look-alikes.
UNITS = {rx(k).pattern: v for k, v in {
    "шт": "шт", "wт": "шт", "уп": "уп.", "уn": "уп.", "м": "м", "м2": "м²", "м²": "м²", "м3": "м³", "м³": "м³",
    "кг": "кг", "т": "т", "л": "л", "год": "год", "рул": "рул.", "пач": "пач.", "посл": "посл.",
}.items()}  # fmt: skip
MONTHS = [rx(m) for m in "січ лют берез квіт трав черв лип серп верес жовт листоп груд".split()]


def to_decimal(text: str) -> Decimal | None:
    digits = re.sub(r"[ '’`]", "", text).replace(",", ".").strip(".")
    if digits.count(".") > 1:
        head, _, tail = digits.rpartition(".")
        digits = head.replace(".", "") + "." + tail
    try:
        return Decimal(digits)
    except InvalidOperation:
        return None


def find_date(text: str) -> date | None:
    numeric = re.search(r"(?<!\d)([\dоo]{1,2})[./]([\dоo]{1,2})[./](\d{4}|\d{2})(?!\d)", text)
    if numeric:
        day, month, year = (int(re.sub("[оo]", "0", g)) for g in numeric.groups())
    else:
        words = re.search(r"(\d{1,2})[»\"]? +([^\W\d]{4,}) +(\d{4})", text)
        if not words:
            return None
        day, year = int(words[1]), int(words[3])
        month = next((i for i, m in enumerate(MONTHS, 1) if m.match(fold(words[2]))), 0)
    try:
        return date(year + 2000 if year < 100 else year, month, day)
    except ValueError:
        return None


def fix_unit(text: str) -> str:
    return UNITS.get(fold(text).rstrip("."), text)


def join(row: list[Cell]) -> str:
    return " ".join(c.text for c in row)


class BaselineExtractor:
    name = "baseline"
    reads_images = False

    def extract(self, file: LoadedFile) -> Extraction:
        rows = [row for page in file.pages for row in page.rows]
        text = "\n".join(join(r) for r in rows)
        folded = [fold(join(r)) for r in rows]

        title = next((i for i, t in enumerate(folded) if INVOICE.search(t) or NOTE.search(t)), None)
        doc_type = DocType.OTHER
        if title is not None:
            doc_type = DocType.INVOICE if INVOICE.search(folded[title]) else DocType.DELIVERY_NOTE

        table = next((i for i, r in enumerate(rows) if table_columns(r)), len(rows))
        header = rows[:table]
        supplier, buyer = parties(header)
        items, end = _items(rows, table)
        issue, due = _dates(header)
        document = Document(
            doc_type=doc_type,
            number=_number(header, title),
            issue_date=issue,
            due_date=due,
            supplier_name=_name(supplier, SUPPLIER),
            supplier_code=_code(supplier),
            supplier_iban=_iban("\n".join(supplier), "\n".join(buyer), text),
            buyer_name=_name(buyer, BUYER),
            buyer_code=_code(buyer),
            currency=_currency(rows, items, text),
            items=items if doc_type is not DocType.OTHER else [],
            **_totals(rows[end:]),
        )
        return Extraction(document)


def currencies(rows: list[list[Cell]], items: list[LineItem]) -> set[str]:
    """Currencies printed on the page. Item names do not count: «Палета EUR 1200х800»."""
    names = {fold(i.name) for i in items} - {""}
    texts = [fold(c.text) for row in rows for c in row]
    texts = [t for t in texts if not any(t in name or name in t for name in names)]
    return {code for code, marker in CURRENCIES.items() if any(map(marker.search, texts))}


def _currency(rows: list[list[Cell]], items: list[LineItem], text: str) -> str | None:
    printed = currencies(rows, items)
    if len(printed) == 1:
        return printed.pop()
    # OCR loses the ₴ sign; a Ukrainian account is the next best evidence.
    return "UAH" if not printed and IBAN.search(text) else None


def _iban(supplier: str, buyer: str, text: str) -> str | None:
    """The supplier's account: from its own block, else the first one that is not in the buyer's."""
    own, theirs, printed = (
        ["UA" + re.sub("[OОоo]", "0", m).replace(" ", "") for m in IBAN.findall(t)] for t in (supplier, buyer, text)
    )
    return next(iter([*own, *(i for i in printed if i not in theirs), *printed]), None)


def _number(header: list[list[Cell]], title: int | None) -> str | None:
    if title is None:
        return None
    after = re.search(r"(?:№|N[°ºoе]|Ne)\s*(.*)", join(header[title]) if title < len(header) else "")
    if after:
        value = re.split(r"\s(?:в[іи]д|дата|складено)\b", " " + after[1], flags=re.I)[0].strip(" :")
        if re.search(r"\d", value):
            # A digit-letter mix like "2026-о113": the letter is a misread zero.
            value = re.sub(r"(?<=[\d-])[оoОO](?=\d)", "0", value)
            return value
        return None
    for row in header:
        for label, value in zip(row, row[1:]):
            if fold(label.text).rstrip(":") in (fold("Номер"), "№"):
                return value.text
    return None


def _dates(header: list[list[Cell]]) -> tuple[date | None, date | None]:
    issue = due = None
    for row in header:
        found = find_date(join(row))
        if not found:
            continue
        label = fold(join(row))
        if DUE.search(label):
            due = due or found
        elif not NOT_ISSUE.search(label):
            issue = issue or found
    return issue, due


def parties(header: list[list[Cell]]) -> tuple[list[str], list[str]]:
    """Text lines that describe the supplier and the buyer."""
    for i, row in enumerate(header):
        left = next((c for c in row if SUPPLIER.search(fold(c.text))), None)
        right = next((c for c in row if BUYER.search(fold(c.text))), None)
        if left and right and left is not right:  # two columns side by side
            first, second = sorted((left, right), key=lambda c: c.x0)
            border = second.x0 - 10
            columns = (
                [join([c for c in r if c.x0 < border]) for r in header[i:]],
                [join([c for c in r if c.x0 >= border]) for r in header[i:]],
            )
            return columns if first is left else columns[::-1]
    parties: dict[str, list[str]] = {"supplier": [], "buyer": []}
    current = None
    for row in header:
        label = fold(row[0].text)
        if SUPPLIER.search(label):
            current = "supplier"
        elif BUYER.search(label):
            current = "buyer"
        if current:
            parties[current].append(join(row))
    return parties["supplier"], parties["buyer"]


def _name(lines: list[str], label: re.Pattern[str]) -> str | None:
    if not lines or not label.search(fold(lines[0])) or CODE_LABEL.search(fold(lines[0].split()[0])):
        return None
    # "Label: name, code ..." | "Label  name" | the name on the next line
    rest = re.sub(r"^\s*[^\s:]+\s*:?\s*", "", lines[0])
    if not rest and len(lines) > 1 and not CODE_LABEL.search(fold(lines[1])):
        rest = lines[1]
    return re.split(r",\s*(?=код|[ЄЕ]ДРПОУ|РНОКПП|м\.|тел)", rest, flags=re.I)[0].strip(" ,") or None


def _code(lines: list[str]) -> str | None:
    for line in lines:
        if not CODE_LABEL.search(fold(line)):
            continue
        digits = re.search(r"(?<!\w)([\dоoОOбЗ]{10}|[\dоoОOбЗ]{8})(?!\w)", line)
        if digits:
            return digits[1].translate(_DIGITS)
    return None


def table_columns(row: list[Cell]) -> dict[str, float] | None:
    """Centre of each known column if the row is a table header."""
    found: dict[str, float] = {}
    for cell in row:
        kind = next((k for k, p in COLUMNS.items() if k not in found and p.search(fold(cell.text))), None)
        if kind:
            found[kind] = (cell.x0 + cell.x1) / 2
    return found if len(found) >= 3 and {"price", "amount"} <= found.keys() else None


def _items(rows: list[list[Cell]], start: int) -> tuple[list[LineItem], int]:
    items: list[LineItem] = []
    columns: dict[str, float] = {}
    for i in range(start, len(rows)):
        row = rows[i]
        if new := table_columns(row):  # also a header repeated on the next page
            columns = new
            continue
        if TOTALS.match(fold(row[0].text)):
            return items, i
        fields: dict[str, list[str]] = {}
        for cell in row:
            is_number = bool(NUMERIC.match(cell.text))
            kinds = [k for k in columns if is_number == (k in ("quantity", "price", "amount"))]
            centre = (cell.x0 + cell.x1) / 2
            if is_number and centre < min(columns.values()) and centre < columns.get("name", 0):
                continue  # row number
            if not is_number and "unit" not in columns and "name" in fields and len(cell.text) <= 5:
                fields.setdefault("unit", []).append(cell.text)  # the unit header was not recognised
            elif kinds:
                fields.setdefault(min(kinds, key=lambda k: abs(columns[k] - centre)), []).append(cell.text)
        numbers = {k: to_decimal(fields[k][0]) for k in ("quantity", "price", "amount") if k in fields}
        name = " ".join(fields.get("name", []))
        if len(numbers) >= 2:
            items.append(
                LineItem(
                    # row number or article code glued to the name
                    name=re.sub(r"^(\d{1,2} )?([A-ZА-Я]{2,4}-\d{3,} ?)?", "", name),
                    unit=fix_unit(" ".join(fields["unit"])) if "unit" in fields else None,
                    quantity=numbers.get("quantity"),
                    unit_price=numbers.get("price"),
                    amount=numbers.get("amount"),
                )
            )
        elif items and name and not numbers:  # wrapped name
            items[-1].name += " " + name
    return items, start if not items else len(rows)


def _totals(rows: list[list[Cell]]) -> dict[str, Decimal | None]:
    subtotal = rate = vat = total = None
    for row in rows:
        text = join(row)
        label = fold(text)
        if WORDS.search(label):
            continue
        amounts = MONEY.findall(re.sub(r"\d+ ?%", "", text))
        amount = to_decimal(amounts[-1]) if amounts else None
        has_vat, without_vat = "пдв" in label or "податок" in label, rx("без *пдв").search(label)
        if without_vat and amount is None:
            rate, vat = Decimal(0), Decimal(0)
        elif without_vat or rx("підсум").search(label):
            subtotal = subtotal if subtotal is not None else amount
        elif has_vat and not rx("(з|із|зі|в т|у т)[ .]*(ч[ .]*)?пдв|сплат|оплат").search(label):
            percent = re.search(r"(\d{1,2}) ?%", text)
            vat, rate = amount, Decimal(percent[1]) if percent else rate
        elif amount is not None and TOTALS.match(label):
            if subtotal is None and not has_vat and rx("^(разом|всього|усього)[: ]*[\\d]").search(label):
                subtotal = amount
            else:
                total = total if total is not None else amount
    return {"subtotal": subtotal, "vat_rate": rate, "vat_amount": vat, "total": total}
