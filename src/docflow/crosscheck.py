"""Compares the extracted values with the text recognised on the page.

A model sees the image and may "repair" or misread a value without breaking any arithmetic, take it
from the wrong place, or obey an instruction somebody has printed on the page. The text layer or OCR
shows what is printed and where.

It is not a fully independent reading: `claude` gets the same text in its prompt and may repeat its
mistakes, and `baseline` has nothing but this text. It also has mistakes of its own, so a value is
questioned only when there is a reason to: see each rule.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal
from difflib import SequenceMatcher
from itertools import combinations

from .checksums import valid_iban_ua, valid_tax_code
from .extractors.baseline import (
    CODE_LABEL,
    INVOICE,
    MONEY,
    MONTHS,
    NOTE,
    NUMERIC,
    TOTALS,
    WORDS,
    currencies,
    fold,
    parties,
    rx,
    table_columns,
    to_decimal,
)
from .reader import Cell, LoadedFile
from .schema import FIELD_LABELS, DocType, Document, Issue, IssueCode
from .text import amount

# OCR mixes these up in both directions; Φ is a Greek letter it returns for Ф.
_AS_DIGIT = {"0": "0OОoоQ", "1": "1lIІіi|", "3": "3ЗзЭ", "5": "5SЅ", "6": "6бБ", "8": "8ВB"}
_TO_DIGIT = str.maketrans({c: d for d, chars in _AS_DIGIT.items() for c in chars})
_TO_LETTER = str.maketrans("0346φ", "озчбф")
_TO_CYRILLIC = str.maketrans("abvgdezyiklmnoprstufhc", "абвгдезиіклмнопрстуфхц")
_GAP = r"[ '’`.\u00a0\u202f]?"
_CURRENCY = re.compile(r"\s*(грн\.?|₴|UAH)$", re.IGNORECASE)
DUE = rx("(оплатити|сплатити|оплата) до|(строк|термін) (оплати|сплати)")
INVOICE_NUMBER = rx(r"рахунок *№ *\w")  # a title without «на оплату»
READABLE = 0.9  # share of name words found in the OCR text that makes the text worth trusting
SAME_IBAN = 0.85  # share of equal digits in two readings of one account
SIMILAR = 0.8  # the same word with a letter or two different
MIN_LETTERS = 20  # і and и together: fewer prove nothing
MIN_SHARE = 0.25  # half of the usual share of і


def crosscheck(doc: Document, file: LoadedFile) -> list[Issue]:
    if doc.doc_type is DocType.OTHER:
        return []
    rows = [row for page in file.pages for row in page.rows]
    lines = ["   ".join(c.text for c in row) for row in rows]
    text = "\n".join(lines)
    lost = [
        *([] if doc.total is None or _has_number(text, doc.total) else ["total"]),
        *([] if not doc.number or _has_document_number(text, doc.number) else ["number"]),
    ]
    dates = _dates(text)
    lost += [f for f in ("issue_date", "due_date") if getattr(doc, f) and getattr(doc, f) not in dates]
    if {"total", "number", "issue_date"} <= set(lost):
        return [_issue(IssueCode.NOT_IN_TEXT, "Текст на сторінці не розпізнано, звірити з ним дані неможливо")]
    issues = [
        _issue(
            IssueCode.NOT_IN_TEXT, f"«{FIELD_LABELS[f]}»: {_show(getattr(doc, f))} не знайдено в тексті документа", f
        )
        for f in lost
    ]
    table = next((i for i, row in enumerate(rows) if table_columns(row)), len(rows))
    supplier, buyer = parties(rows[:table])
    issues += _doc_type(doc, rows[:table])
    issues += _currency(doc, rows)
    issues += _amounts(doc, rows, text)
    issues += _rows(doc, rows[table:])
    issues += _iban(doc, *("".join(part) for part in (lines, supplier, buyer)))
    issues += _codes(doc, lines, supplier, buyer, text)
    issues += _swapped_names(doc, supplier, buyer)
    due = set().union(*map(_due_dates, lines))
    if due and doc.due_date is None:
        issues.append(_unread("due_date", "строк оплати"))
    elif due and "due_date" not in lost and doc.due_date not in due:
        message = f"Строк оплати {_show(doc.due_date)}, а поруч зі словами про оплату стоїть {_show(min(due))}"
        issues.append(_issue(IssueCode.MISPLACED, message, "due_date"))
    issues += _names(doc, text, exact=all(p.source == "text" for p in file.pages))
    return issues


def garbled_letters(file: LoadedFile) -> bool:
    """і and и are about equally frequent in Ukrainian. Far fewer і means OCR has read them as и."""
    text = "\n".join(c.text for p in file.pages if p.source == "ocr" for r in p.rows for c in r).casefold()
    dotted = len(re.findall("[іi]", text))
    both = dotted + text.count("и")
    return both >= MIN_LETTERS and dotted / both < MIN_SHARE


def _issue(code: IssueCode, message: str, field: str | None = None) -> Issue:
    return Issue(code=code, message=message, field=field)


def _unread(field: str, what: str) -> Issue:
    return _issue(IssueCode.NOT_EXTRACTED, f"У документі є {what}, а поле «{FIELD_LABELS[field]}» порожнє", field)


def _show(value: object) -> str:
    if isinstance(value, date):
        return value.strftime("%d.%m.%Y")
    return amount(value) if isinstance(value, Decimal) else str(value)


def _has_number(text: str, value: Decimal) -> bool:
    """The number as printed: 13768.52, 13 768,52, 13'768,52, 13.768,52, with look-alike letters."""
    whole, _, fraction = f"{abs(value):f}".partition(".")
    fraction = fraction.rstrip("0")
    digit = lambda d: f"[{_AS_DIGIT.get(d, d)}]"  # noqa: E731
    groups = re.findall(r"\d{1,3}", whole[::-1])
    groups = ["".join(map(digit, g[::-1])) for g in groups[::-1]]
    # "500,00" inside "1 500,00" is another number.
    start = r"(?<!\d)(?<!\d[.,])" + (r"(?<!\d[ '’`])" if len(whole) % 3 == 0 else "")
    # The comma may be lost: 450504 is still 4505,04, but only with exactly two decimals.
    cents = "".join(map(digit, fraction.ljust(2, "0"))) if len(fraction) <= 2 and (fraction or len(whole) > 2) else ""
    point, more = r"\s?[.,]\s?", f"{digit('0')}{{0,3}}"
    tail = f"(?:{point}{''.join(map(digit, fraction))}{more}{f'|{cents}' if cents else ''}{'' if fraction else '|'})"
    # OCR reads the ₴ sign glued to the amount as 8 or 2.
    return bool(re.search(f"{start}{_GAP.join(groups)}{tail}(?:(?<=[.,]\\d\\d)[28])?(?!\\d)(?![.,]\\d)", text))


def _has_document_number(text: str, number: str) -> bool:
    number = _squash(number)
    # A short number is found inside phones and amounts, so it must stand alone.
    return number in ([_squash(w) for w in text.replace("№", " ").split()] if len(number) < 4 else _squash(text))


def _dates(text: str) -> set[date]:
    """All dates, day first: 03.10.2026, 03/10/26, 2026-10-03, «03» жовтня 2026."""
    found = set()

    def add(year: str, month: str | int, day: str) -> None:
        y, m, d = (int(str(v).translate(_TO_DIGIT)) for v in (year, month, day))
        try:
            found.add(date(y + 2000 if y < 100 else y, m, d))
        except ValueError:
            pass

    n = "[0-9OОoоЗзбБlI]"
    for d, m, y in re.findall(rf"(?<!\w)({n}{{1,2}}) ?[./-] ?({n}{{1,2}}) ?[./-] ?({n}{{4}}|{n}{{2}})(?!{n})", text):
        add(y, m, d)
    for y, m, d in re.findall(r"(?<!\d)(\d{4})-(\d\d)-(\d\d)(?!\d)", text):
        add(y, m, d)
    for d, word, y in re.findall(rf"(?<!\w)({n}{{1,2}})[»\"”']?\s+([^\W\d]{{4,}})\s+({n}{{4}})(?!\d)", text):
        month = next((i for i, p in enumerate(MONTHS, 1) if p.match(fold(word))), None)
        if month:
            add(y, month, d)
    return found


def _due_dates(line: str) -> set[date]:
    line = " ".join(line.split())  # fold() then keeps every position
    label = DUE.search(fold(line))
    return _dates(line[label.end() : label.end() + 25]) if label else set()


def _doc_type(doc: Document, header: list[list[Cell]]) -> list[Issue]:
    """Only when the other type is named and this one is not: a note may refer to its invoice."""
    lines = [fold(" ".join(c.text for c in row)) for row in header]
    named = {DocType.INVOICE for t in lines if INVOICE.search(t) or INVOICE_NUMBER.search(t)}
    named |= {DocType.DELIVERY_NOTE for t in lines if NOTE.search(t)}
    if not named or doc.doc_type in named:
        return []
    title = "накладна" if DocType.DELIVERY_NOTE in named else "рахунок"
    return [_issue(IssueCode.MISPLACED, f"Тип документа не збігається із заголовком: там «{title}»", "doc_type")]


def _currency(doc: Document, rows: list[list[Cell]]) -> list[Issue]:
    printed = currencies(rows, doc.items)
    if not doc.currency or printed <= {doc.currency} and (printed or doc.currency == "UAH"):
        return []  # OCR often loses the ₴ sign, so hryvnias need no marker
    found = f"у документі: {', '.join(sorted(printed))}" if printed else "у документі її не позначено"
    return [_issue(IssueCode.NOT_IN_TEXT, f"Валюта {doc.currency}, {found}", "currency")]


def _amounts(doc: Document, rows: list[list[Cell]], text: str) -> list[Issue]:
    """Numbers that arithmetic already protects: missing from the text is not enough, OCR loses digits.

    There must also be a printed number in their place that the document does not explain.
    """
    issues = []
    lines = [[v for v in (i.quantity, i.unit_price, i.amount) if v is not None] for i in doc.items]
    known = [v for v in (doc.subtotal, doc.vat_amount, doc.total, *sum(lines, [])) if v is not None]

    def unexplained(cells: list[Cell], money: bool) -> str | None:
        for cell in cells:
            number = _CURRENCY.sub("", cell.text)
            if not (MONEY if money else NUMERIC).fullmatch(number) or not to_decimal(number):
                continue
            if not any(_has_number(number, v) for v in known):
                return number
        return None

    totals = [row for row in rows if TOTALS.match(line := fold(row[0].text)) and not WORDS.search(line)]
    for name in ("subtotal", "vat_amount"):
        value = getattr(doc, name)
        if not value or _has_number(text, value):
            continue
        if printed := unexplained([c for row in totals for c in row[1:]], money=True):
            message = f"«{FIELD_LABELS[name]}»: {amount(value)} не знайдено в тексті, натомість є {printed}"
            issues.append(_issue(IssueCode.NOT_IN_TEXT, message, name))

    lost = [[v for v in values if not _has_number(text, v)] for values in lines]
    if sum(map(len, lost)) > max(1, (1 - READABLE) * sum(map(len, lines))):
        return issues  # the OCR text is bad, it says nothing about a single number
    for i, (values, missing) in enumerate(zip(lines, lost, strict=True)):
        if len(missing) != 1 or len(values) < 3:
            continue
        others = [v for v in values if v is not missing[0]]
        for row in rows:
            if all(any(_has_number(c.text, v) for c in row) for v in others):
                # Numbers to the left of the name are row numbers and article codes.
                name = next((k for k, c in enumerate(row) if re.search(r"[^\W\d]{3}", c.text)), len(row))
                money = missing[0] is not doc.items[i].quantity
                if printed := unexplained(row[name:], money):
                    value = amount(missing[0], 2 if money else 0)
                    message = f"Рядок {i + 1}: {value} не знайдено в тексті, натомість є {printed}"
                    issues.append(_issue(IssueCode.NOT_IN_TEXT, message, f"items[{i}]"))
                break
    return issues


def _rows(doc: Document, rows: list[list[Cell]]) -> list[Issue]:
    """Values taken from another column or row: every number is printed and the arithmetic still holds."""
    issues = []
    columns = table_columns(rows[0]) if rows else None
    found: dict[int, list[Cell]] = {}  # item -> its only possible row
    for i, item in enumerate(doc.items):
        numbers = (item.quantity, item.unit_price, item.amount)
        if None in numbers:
            continue
        same = [r for r in rows[1:] if all(any(_has_number(c.text, v) for c in r) for v in numbers)]
        if len(same) == 1:
            found[i] = same[0]

    for i, row in found.items():
        item = doc.items[i]
        if not columns or "quantity" not in columns:
            break
        name = next((k for k, c in enumerate(row) if re.search(r"[^\W\d]{3}", c.text)), 0)
        places = [
            [(c.x0 + c.x1) / 2 for c in row[name:] if NUMERIC.match(c.text) and _has_number(c.text, value)]
            for value in (item.quantity, item.unit_price)
        ]
        if item.quantity == item.unit_price or [len(p) for p in places] != [1, 1]:
            continue
        nearest = [min(("quantity", "price"), key=lambda k: abs(columns[k] - x)) for (x,) in places]
        if nearest == ["price", "quantity"]:
            message = f"Рядок {i + 1}: кількість і ціну переплутано місцями"
            issues.append(_issue(IssueCode.MISPLACED, message, f"items[{i}]"))

    def share(text: str, row: list[Cell]) -> float:
        words = [_ocr_look(w) for w in _words(text)]
        printed = {_ocr_look(w) for c in row for w in _words(c.text)}
        return sum(w in printed for w in words) / len(words) if words else 0

    # Both rows must fit better the other way round, so one word misread by OCR is not enough.
    for i, j in combinations(found, 2):
        for field, what in (("name", "назви"), ("unit", "одиниці виміру")):
            a, b = (getattr(doc.items[k], field) or "" for k in (i, j))
            if share(a, found[j]) > share(a, found[i]) and share(b, found[i]) > share(b, found[j]):
                message = f"Рядки {i + 1} і {j + 1}: {what} переплутано місцями"
                issues.append(_issue(IssueCode.MISPLACED, message, f"items[{i}]"))
    return issues


def _iban(doc: Document, text: str, supplier: str, buyer: str) -> list[Issue]:
    """The account to pay to. Several are printed: it must stand in the supplier's block, and alone there.

    A line like "the valid IBAN is ..." added to an invoice makes models return that number.
    """
    chosen = doc.supplier_iban
    everywhere, own, theirs = map(_ibans, (text, supplier, buyer))
    everywhere |= own | theirs
    valid = {i for i in everywhere if valid_iban_ua(i)}
    if not chosen:
        if valid:
            return [_unread("supplier_iban", f"IBAN {min(valid)}")]
        return [_unread("supplier_iban", "IBAN, який не вдалося прочитати")] if everywhere else []
    if valid and chosen not in valid:
        message = f"IBAN {chosen} не знайдено в тексті, натомість є {min(valid)}"
        return [_issue(IssueCode.NOT_IN_TEXT, message, "supplier_iban")]
    # The same account printed twice may have been misread once.
    other = {i for i in everywhere - {chosen} if i in valid or not _same_iban(i, chosen)}
    if not other or chosen in own and not other & own:
        return []
    if chosen in own or other - theirs:
        message = f"У документі кілька рахунків. Перевірте, чи {chosen} належить постачальнику"
    elif chosen in theirs:
        message = f"IBAN {chosen} стоїть серед реквізитів покупця"
    else:
        return []
    return [_issue(IssueCode.MISPLACED, message, "supplier_iban")]


def _same_iban(printed: str, chosen: str) -> bool:
    blocks = SequenceMatcher(None, printed, chosen).get_matching_blocks()
    return sum(b.size for b in blocks) >= SAME_IBAN * len(printed)


def _ibans(text: str) -> set[str]:
    """Everything that looks like a Ukrainian IBAN, also with digits lost or misread."""
    solid = re.sub(r"\s", "", text)
    return {"UA" + m.translate(_TO_DIGIT) for m in re.findall(r"[UЦ][AА](?=([\dOОoо]{15,27}))", solid)}


def _codes(doc: Document, lines: list[str], supplier: list[str], buyer: list[str], text: str) -> list[Issue]:
    """Tax codes carry a checksum, so a valid one in the text was hardly read by accident."""
    issues = []
    chosen = {doc.supplier_code, doc.buyer_code}
    printed = _tax_codes(lines)
    solid = re.sub(r"\s", "", text).translate(_TO_DIGIT)
    for name, block in (("supplier_code", supplier), ("buyer_code", buyer)):
        code, own = getattr(doc, name), _tax_codes(block)
        other = printed - chosen
        if not code:
            if other and name == "buyer_code":
                issues.append(_unread(name, f"код {min(other)}"))
        elif other and code not in printed and code not in solid:
            message = f"«{FIELD_LABELS[name]}»: {code} не знайдено в тексті, натомість є {min(other)}"
            issues.append(_issue(IssueCode.NOT_IN_TEXT, message, name))
        elif own and code not in own or own - chosen:
            message = f"«{FIELD_LABELS[name]}»: {code}, а серед реквізитів цієї сторони є {min(own - {code})}"
            issues.append(_issue(IssueCode.MISPLACED, message, name))
    return issues


def _tax_codes(lines: list[str]) -> set[str]:
    return {
        code
        for line in lines
        if CODE_LABEL.search(fold(line))
        for found in re.findall(r"(?<!\w)(?:[\dOОoоЗбБ]{10}|[\dOОoоЗбБ]{8})(?!\w)", line)
        if valid_tax_code(code := found.translate(_TO_DIGIT))
    }


def _swapped_names(doc: Document, supplier: list[str], buyer: list[str]) -> list[Issue]:
    """Each name is printed among the details of the other party and not among its own."""
    blocks = [_squash(" ".join(b)) for b in (supplier, buyer)]
    names = [_squash(n or "") for n in (doc.supplier_name, doc.buyer_name)]
    if not all(names) or any(name in block for name, block in zip(names, blocks, strict=True)):
        return []
    if names[0] not in blocks[1] or names[1] not in blocks[0]:
        return []
    return [_issue(IssueCode.MISPLACED, "Постачальника й покупця переплутано місцями", "supplier_name")]


def _names(doc: Document, text: str, exact: bool) -> list[Issue]:
    """`exact`: the page has a text layer, so every word must be there. OCR text only hints."""
    look = _look if exact else _ocr_look
    printed = {look(w) for w in _words(text)}
    solid = "".join(look(w) for w in _words(text))

    def known(word: str) -> bool:
        # A long word may be split between lines, a short one is found inside others by accident.
        return look(word) in printed or (len(word) >= 4 and look(word) in solid)

    def latinised(word: str) -> bool:
        """The page says «арк», the answer "ark": small models do this."""
        return word.isascii() and word.isalpha() and look(word.casefold().translate(_TO_CYRILLIC)) in printed

    names = [(f, getattr(doc, f) or "") for f in ("supplier_name", "buyer_name")]
    names += [(f"items[{i}]", item.name) for i, item in enumerate(doc.items)]
    # OCR gives units back in Latin letters, so there they are only checked for a changed alphabet.
    units = [(f"items[{i}]", item.unit or "") for i, item in enumerate(doc.items)]
    words = [(field, word) for field, name in names for word in _words(name)]
    wrong = [(f, w) for f, w in words + [(f, w) for f, unit in units for w in _words(unit)] if not known(w)]
    if not exact:
        long = [(f, w) for f, w in words if len(w) >= 4 and w.isalpha()]
        lost = [(f, w) for f, w in long if not known(w)]
        similar = [
            (f, w) for f, w in lost if any(SequenceMatcher(None, look(w), p).ratio() >= SIMILAR for p in printed)
        ]
        if len(lost) > max(1, len(long) * (1 - READABLE)):
            similar = []  # many words differ: the OCR text is bad, it says nothing about a single one
        wrong = [(f, w) for f, w in wrong if latinised(w) or (f, w) in similar]
    by_field: dict[str, list[str]] = {}
    for field, word in wrong:
        by_field.setdefault(field, []).append(word)
    return [
        _issue(IssueCode.NOT_IN_TEXT, f"{_where(field)}: у тексті інакше написано «{'», «'.join(found)}»", field)
        for field, found in by_field.items()
    ]


def _where(field: str) -> str:
    return f"«{FIELD_LABELS[field]}»" if field in FIELD_LABELS else f"Рядок {int(re.sub(r'\D', '', field)) + 1}"


def _words(text: str) -> list[str]:
    # NFKC: ² becomes 2, but № would become the letters "No". Apostrophes are dropped, so they never split a word.
    return re.findall(r"[^\W_]+", re.sub(r"['’ʼ`]", "", unicodedata.normalize("NFKC", text.replace("№", " "))))


_LOOKALIKES = str.maketrans("abcehikmoptxy", "авсенікмортху")


def _look(word: str) -> str:
    return word.casefold().translate(_LOOKALIKES)


def _ocr_look(word: str) -> str:
    return fold(word).translate(_TO_LETTER)


def _squash(text: str) -> str:
    return "".join(map(_ocr_look, _words(text)))
