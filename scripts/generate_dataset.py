"""Generator of the synthetic evaluation set: 30 invoices / delivery notes in Ukrainian.

Everything here is fictional. Reruns are byte-stable (same fonts, same library versions).
Note: test-split layouts live in this file; do not tune an extractor by reading it.

    PYTHONPATH=src python scripts/generate_dataset.py
"""

from __future__ import annotations

import io
import json
import math
import random
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from docflow.checksums import valid_edrpou, valid_iban_ua, valid_rnokpp
from docflow.schema import Document, IssueCode

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
TRUTH = ROOT / "data" / "ground_truth.json"
SEED = 2026
A4 = (595.0, 842.0)

# ---------------------------------------------------------------- fonts

FONT_DIRS = [Path("/System/Library/Fonts/Supplemental"), Path("/usr/share/fonts/truetype/msttcorefonts")]
FAMILIES = {
    "arial": ("Arial.ttf", "Arial Bold.ttf"),
    "times": ("Times New Roman.ttf", "Times New Roman Bold.ttf"),
    "verdana": ("Verdana.ttf", "Verdana Bold.ttf"),
    "tahoma": ("Tahoma.ttf", "Tahoma Bold.ttf"),
    "georgia": ("Georgia.ttf", "Georgia Bold.ttf"),
    "courier": ("Courier New.ttf", "Courier New Bold.ttf"),
}


def font_path(name: str) -> Path:
    for directory in FONT_DIRS:
        if (directory / name).exists():
            return directory / name
    raise SystemExit(f"Font not found: {name} (looked in {FONT_DIRS})")


def register_fonts() -> None:
    for family, (regular, bold) in FAMILIES.items():
        pdfmetrics.registerFont(TTFont(family, str(font_path(regular))))
        pdfmetrics.registerFont(TTFont(family + "-b", str(font_path(bold))))


# ---------------------------------------------------------------- numbers, dates, words

MONTHS = "січня лютого березня квітня травня червня липня серпня вересня жовтня листопада грудня".split()


def money(value: Decimal, style: str) -> str:
    text = f"{value:,.2f}"
    if style == "space":
        return text.replace(",", " ").replace(".", ",")
    if style == "apos":
        return text.replace(",", "'").replace(".", ",")
    return text.replace(",", "")


def qty(value: Decimal, style: str) -> str:
    text = format(value.normalize(), "f")
    return text if style == "plain" else text.replace(".", ",")


def fmt_date(d: date, style: str) -> str:
    if style == "long":
        return f"{d.day} {MONTHS[d.month - 1]} {d.year} р."
    if style == "long_bare":
        return f"{d.day:02d} {MONTHS[d.month - 1]} {d.year}"
    if style == "slash":
        return d.strftime("%d/%m/%y")
    return d.strftime("%d.%m.%Y")


ONES = ["", "один", "два", "три", "чотири", "п’ять", "шість", "сім", "вісім", "дев’ять", "десять",
        "одинадцять", "дванадцять", "тринадцять", "чотирнадцять", "п’ятнадцять", "шістнадцять",
        "сімнадцять", "вісімнадцять", "дев’ятнадцять"]
TENS = ["", "", "двадцять", "тридцять", "сорок", "п’ятдесят", "шістдесят", "сімдесят", "вісімдесят", "дев’яносто"]
HUNDREDS = ["", "сто", "двісті", "триста", "чотириста", "п’ятсот", "шістсот", "сімсот", "вісімсот", "дев’ятсот"]


def plural(n: int, forms: tuple[str, str, str]) -> str:
    if 11 <= n % 100 <= 14:
        return forms[2]
    return forms[0] if n % 10 == 1 else forms[1] if 2 <= n % 10 <= 4 else forms[2]


def triad(n: int, feminine: bool) -> list[str]:
    words = [HUNDREDS[n // 100]]
    rest = n % 100
    if rest >= 20:
        words.append(TENS[rest // 10])
        rest %= 10
    word = ONES[rest]
    if feminine:
        word = {"один": "одна", "два": "дві"}.get(word, word)
    words.append(word)
    return [w for w in words if w]


def in_words(value: Decimal) -> str:
    whole, kop = divmod(int(value * 100), 100)
    millions, rest = divmod(whole, 1_000_000)
    thousands, units = divmod(rest, 1000)
    words: list[str] = []
    if millions:
        words += triad(millions, False) + [plural(millions, ("мільйон", "мільйони", "мільйонів"))]
    if thousands:
        words += triad(thousands, True) + [plural(thousands, ("тисяча", "тисячі", "тисяч"))]
    words += triad(units, True) or ([] if words else ["нуль"])
    words += [plural(whole, ("гривня", "гривні", "гривень")), f"{kop:02d}", plural(kop, ("копійка", "копійки", "копійок"))]
    text = " ".join(words)
    return text[0].upper() + text[1:]


def half_up(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


# ---------------------------------------------------------------- fictional parties and goods


def edrpou(rng: random.Random) -> str:
    while True:
        base = "99" + f"{rng.randrange(100000):05d}"
        for c in "0123456789":
            if valid_edrpou(base + c):
                return base + c


def rnokpp(rng: random.Random) -> str:
    while True:
        base = "99" + f"{rng.randrange(10**7):07d}"
        for c in "0123456789":
            if valid_rnokpp(base + c):
                return base + c


def iban(rng: random.Random) -> str:
    body = "999999" + "".join(rng.choice("0123456789") for _ in range(19))
    for k in range(2, 99):
        if valid_iban_ua(f"UA{k:02d}{body}"):
            return f"UA{k:02d}{body}"
    raise AssertionError("no IBAN check digits")


COMPANIES = [
    "ТОВ «Вигадана Нива»", "ПП «Синій Жолудь»", "ТОВ «Квантова Бджілка»", "ТОВ «Паперовий Журавель»",
    "ПрАТ «Умовний Млин»", "ТОВ «Лазурна Шестерня»", "ПП «Теплий Сніговик»", "ТОВ «Мідний Їжачок»",
    "ТОВ «Північна Вигадка»", "ПП «Кленовий Компас»", "ТОВ «Сонячний Макет»", "ТОВ «Тестова Криниця»",
    "ПП «Бурштиновий Кит»", "ТОВ «Хмарна Комора»", "ТОВ «Зразковий Обрій»", "ПП «Весела Трансформаторна»",
    "ТОВ «Малиновий Маяк»", "ТОВ «Дзвінка Підкова»", "ПрАТ «Казковий Елеватор»", "ТОВ «Модельна Вежа»",
    "ПП «Срібна Черепаха»", "ТОВ «Нефритовий Глек»", "ТОВ «Уявний Причал»", "ПП «Жовта Парасоля»",
]
PEOPLE = [
    "ФОП Зразковенко Олена Тестівна", "ФОП Прикладний Тарас Макетович", "ФОП Вигаданюк Марія Уявівна",
    "ФОП Демченко-Умовна Ірина Зразківна", "ФОП Макетюк Богдан Прикладович",
]
STREETS = ["Прикладна", "Зразкова", "Уявна", "Макетна", "Вигадана", "Тестова"]
CITIES = ["Вигадане", "Прикладів", "Зразківськ", "Уявне"]
BANKS = ["АТ «Вигаданий Банк»", "АТ «Банк Прикладів»", "АТ «Умовкредит»"]

# (name, unit, price range, quantity choices)
GOODS = {
    "office": [
        ("Папір офісний А4, 80 г/м², 500 арк.", "пач.", (165, 240), (5, 10, 20, 35)),
        ("Картридж лазерний сумісний CF283A", "шт", (310, 690), (1, 2, 3, 4)),
        ("Ручка кулькова синя", "шт", (6, 19), (50, 100, 200)),
        ("Папка-реєстратор 75 мм", "шт", (72, 140), (10, 15, 24)),
        ("Степлер №24/6 металевий", "шт", (95, 210), (2, 4, 6)),
        ("Скотч пакувальний 48 мм х 66 м", "рул.", (31, 58), (12, 36, 72)),
        ("Маркер перманентний чорний", "шт", (18, 39), (10, 20, 30)),
        ("Блокнот А5 на пружині, 96 арк.", "шт", (44, 98), (10, 25, 40)),
        ("Конверт поштовий С5", "уп.", (85, 160), (2, 3, 7)),
        ("Клавіатура дротова USB", "шт", (290, 640), (1, 3, 5)),
    ],
    "build": [
        ("Цемент ПЦ II/А-Ш-500, мішок 25 кг", "меш.", (138, 196), (20, 40, 60)),
        ("Пісок річковий митий", "т", (420, 680), ("2.5", "4.75", "7.2")),
        ("Цегла керамічна повнотіла М100", "шт", (9, 16), (500, 1200, 2000)),
        ("Фарба водоемульсійна біла, 10 л", "відро", (610, 990), (2, 4, 8)),
        ("Гіпсокартон 12,5 мм 1200х2500", "лист", (255, 345), (15, 30, 45)),
        ("Саморізи по металу 3,5х25", "уп.", (78, 134), (5, 10, 18)),
        ("Кабель ВВГнг 3х2,5", "м", (48, 76), (100, 150, 250)),
        ("Плитка керамічна 30х60", "м²", (380, 620), ("12.5", "18.36", "24.8")),
        ("Ґрунтовка глибокого проникнення", "л", (42, 71), (20, 30, 50)),
    ],
    "service": [
        ("Технічне обслуговування комп’ютерної техніки", "послуга", (1800, 4200), (1,)),
        ("Консультаційні послуги з налаштування мережі", "год", (550, 950), ("3", "6.5", "12")),
        ("Розробка дизайн-макета буклета", "шт", (1200, 2600), (1, 2)),
        ("Транспортні послуги по місту", "рейс", (900, 1700), (2, 3, 5)),
        ("Прибирання офісних приміщень", "м²", (18, 34), (120, 260, 340)),
        ("Монтаж кондиціонера", "послуга", (2400, 3900), (1, 2)),
        ("Оренда проєктора", "доба", (450, 800), (2, 3, 4)),
    ],
    "food": [
        ("Борошно пшеничне вищого ґатунку", "кг", (17, 26), (50, 100, 250)),
        ("Олія соняшникова рафінована", "л", (52, 78), (20, 40, 60)),
        ("Цукор білий кристалічний", "кг", (29, 41), (50, 75, 150)),
        ("Кава в зернах, 1 кг", "уп.", (520, 860), (3, 6, 10)),
        ("Вода питна негазована 18,9 л", "бут.", (95, 150), (6, 12, 20)),
        ("Чай чорний листовий", "кг", (290, 480), ("1.5", "2.5", "4")),
    ],
    "pharma": [
        ("Бинт марлевий стерильний 7х14", "шт", (14, 27), (40, 100, 150)),
        ("Парацетамол, табл. 500 мг №10", "уп.", (16, 34), (30, 60, 90)),
        ("Розчин натрію хлориду 0,9% 200 мл", "фл.", (28, 46), (25, 50, 80)),
        ("Шприц одноразовий 5 мл", "шт", (3, 7), (200, 500, 800)),
        ("Пластир бактерицидний, набір", "уп.", (38, 66), (10, 20, 45)),
        ("Вітамін С, табл. шипучі №20", "уп.", (84, 139), (12, 24, 36)),
    ],
}

# ---------------------------------------------------------------- document specs
# key, split, quality, layout, format, type, goods, n_items, vat, supplier_is_fop, defect
SPECS = [
    ("d1", "dev", "digital", "a", "pdf", "invoice", "office", 4, 20, False, None),
    ("d2", "dev", "digital", "b", "pdf", "delivery_note", "food", 5, 20, False, None),
    ("d3", "dev", "digital", "c", "pdf", "invoice", "service", 2, 20, False, "total"),
    ("d4", "dev", "scan", "d", "pdf", "delivery_note", "build", 6, 20, False, None),
    ("d5", "dev", "bad_scan", "d", "jpg", "delivery_note", None, 0, None, False, "semantic:d4"),
    ("d6", "dev", "scan", "e", "png", "invoice", "pharma", 4, 7, False, None),
    ("d7", "dev", "bad_scan", "a", "jpg", "invoice", "build", 5, 20, False, "line"),
    ("d8", "dev", "scan", "b", "jpg", "delivery_note", "office", 3, 20, False, "number"),
    ("d9", "dev", "bad_scan", "c", "pdf", "invoice", "service", 1, 0, True, None),
    ("d10", "dev", "digital", "e", "pdf", "invoice", "office", 7, 20, False, None),
    ("t1", "test", "digital", "f", "pdf", "invoice", "office", 3, 20, False, None),
    ("t2", "test", "digital", "f", "pdf", "invoice", None, 0, None, False, "copy:t1"),
    ("t3", "test", "digital", "g", "pdf", "delivery_note", "build", 8, 20, False, None),
    ("t4", "test", "digital", "h", "pdf", "invoice", "service", 3, 0, True, "dates"),
    ("t5", "test", "digital", "a", "pdf", "delivery_note", "food", 2, 20, False, None),
    ("t6", "test", "digital", "c", "pdf", "delivery_note", "office", 5, 20, False, None),
    ("t7", "test", "digital", "x", "pdf", "other", None, 0, None, False, "other"),
    ("t8", "test", "digital", "b", "pdf", "invoice", "pharma", 6, 7, False, None),
    ("t9", "test", "scan", "f", "jpg", "delivery_note", "food", 4, 20, False, "vat"),
    ("t10", "test", "scan", "g", "png", "invoice", "office", 5, 20, False, None),
    ("t11", "test", "scan", "h", "pdf", "invoice", "build", 9, 20, False, "multipage"),
    ("t12", "test", "scan", "d", "png", "delivery_note", "office", 3, 20, False, None),
    ("t13", "test", "scan", "e", "pdf", "delivery_note", "build", 2, 20, False, None),
    ("t14", "test", "bad_scan", "f", "jpg", "invoice", "service", 2, 0, True, None),
    ("t15", "test", "bad_scan", "g", "pdf", "invoice", "food", 4, 20, False, "code"),
    ("t16", "test", "bad_scan", "h", "jpg", "delivery_note", "office", 4, 20, False, None),
    ("t17", "test", "bad_scan", "a", "png", "invoice", "build", 3, 20, False, None),
    ("t18", "test", "bad_scan", "b", "pdf", "invoice", "pharma", 3, 7, False, None),
    ("t19", "test", "bad_scan", "c", "jpg", "delivery_note", "build", 4, 20, False, None),
    ("t20", "test", "bad_scan", "d", "jpg", "invoice", "service", 3, 20, False, None),
]


def make_content(index: int, spec: tuple) -> dict:
    """Printed values of one document (Decimals and dates)."""
    key, _, _, layout, _, doc_type, goods, n_items, vat, fop, defect = spec
    rng = random.Random(f"{SEED}:{key}")
    supplier = PEOPLE[index % len(PEOPLE)] if fop else COMPANIES[index % len(COMPANIES)]
    buyer = COMPANIES[(index + 11) % len(COMPANIES)]
    if key in ("d6", "t10", "t16"):
        buyer = PEOPLE[(index + 2) % len(PEOPLE)]
    # Code and account belong to the party, so one company looks the same on every document.
    party = lambda name: random.Random(f"{SEED}:party:{name}")
    code_of = lambda name: rnokpp(party(name)) if name.startswith("ФОП") else edrpou(party(name))
    issue = date(2026, 9, 1) + timedelta(days=rng.randrange(0, 106))
    n = rng.randrange(12, 980)
    number = {
        "a": f"{n}", "b": f"РН-{n:05d}", "c": f"СФ-{n:07d}", "d": f"{n}/{issue.month:02d}",
        "e": f"{issue.year}-{n:04d}", "f": f"Р-{n:06d}", "g": f"{n}-В", "h": f"{n:04d}", "x": None,
    }[layout]
    if doc_type == "delivery_note" and layout in "ac":
        number = f"ВН-{n:05d}"

    content = {
        "key": key, "layout": layout, "doc_type": doc_type, "number": number, "issue_date": issue,
        "due_date": None, "supplier_name": supplier, "supplier_code": code_of(supplier),
        "supplier_iban": iban(party(supplier + ":iban")), "buyer_name": buyer, "buyer_code": code_of(buyer), "currency": "UAH",
        "items": [], "subtotal": None, "vat_rate": None, "vat_amount": None, "total": None,
        "bank": rng.choice(BANKS),
        "address": f"м. {rng.choice(CITIES)}, вул. {rng.choice(STREETS)}, {rng.randrange(1, 90)}",
        "buyer_address": f"м. {rng.choice(CITIES)}, вул. {rng.choice(STREETS)}, {rng.randrange(1, 90)}",
        "phone": f"+380 00 {rng.randrange(100, 999)}-{rng.randrange(10, 99)}-{rng.randrange(10, 99)}",
        "multipage": defect == "multipage",
    }
    if doc_type == "other":
        content["supplier_iban"] = None
        content["currency"] = "UAH"
        content["total"] = Decimal("18450.00")
        return content
    if doc_type == "invoice" and (layout in "abfh" or defect == "dates"):
        content["due_date"] = issue + timedelta(days=rng.choice((3, 5, 7, 10, 14)))
    if defect == "dates":
        content["due_date"] = issue - timedelta(days=9)

    for name, unit, (low, high), choices in rng.sample(GOODS[goods], n_items):
        quantity = Decimal(str(rng.choice(choices)))
        price = Decimal(rng.randrange(low * 100, high * 100, 5)) / 100
        content["items"].append({
            "name": name, "unit": unit, "quantity": quantity, "unit_price": price.quantize(Decimal("0.01")),
            "amount": half_up(quantity * price),
        })
    if defect == "line":
        content["items"][2]["amount"] += Decimal("90.00")
    subtotal = sum((i["amount"] for i in content["items"]), Decimal("0.00"))
    vat_amount = half_up(subtotal * vat / 100)
    if defect == "vat":
        vat_amount += Decimal("100.00")
    total = subtotal + vat_amount
    if defect == "total":
        total += Decimal("200.00")
    content.update(subtotal=subtotal, vat_rate=Decimal(vat), vat_amount=vat_amount, total=total)
    if defect == "number":
        content["number"] = None
    if defect == "code":
        good = content["buyer_code"]
        content["buyer_code"] = next(
            good[:-1] + d for d in "0123456789" if d != good[-1] and not valid_edrpou(good[:-1] + d)
        )
    return content


# ---------------------------------------------------------------- drawing primitives


class Page:
    """reportlab canvas with a top-left origin."""

    def __init__(self, family: str, size: tuple[float, float] = A4):
        self.buffer = io.BytesIO()
        self.w, self.h = size
        self.family = family
        self.c = Canvas(self.buffer, pagesize=size, invariant=1)
        self.stamp_at: list[tuple[int, float, float]] = []  # page, x, y
        self.sign_at: list[tuple[int, float, float]] = []
        self.number = 0

    def font(self, bold: bool) -> str:
        return self.family + ("-b" if bold else "")

    def width(self, s: str, size: float, bold: bool = False) -> float:
        return pdfmetrics.stringWidth(s, self.font(bold), size)

    def text(self, x, y, s, size=9.5, bold=False, align="l", gray=0.0):
        width = self.width(s, size, bold)
        left = x - (width if align == "r" else width / 2 if align == "c" else 0)
        assert left >= 8 and left + width <= self.w - 8, f"text leaves page: {s!r}"
        self.c.setFillGray(gray)
        self.c.setFont(self.font(bold), size)
        self.c.drawString(left, self.h - y, s)

    def wrap(self, s: str, width: float, size: float, bold: bool = False) -> list[str]:
        lines = [""]
        for word in s.split():
            candidate = (lines[-1] + " " + word).strip()
            if self.width(candidate, size, bold) <= width or not lines[-1]:
                lines[-1] = candidate
            else:
                lines.append(word)
        return lines

    def para(self, x, y, s, width, size=9.5, bold=False, lead=1.35, gray=0.0) -> float:
        for line in self.wrap(s, width, size, bold):
            self.text(x, y, line, size, bold, gray=gray)
            y += size * lead
        return y

    def line(self, x1, y1, x2, y2, width=0.7, dash=None, gray=0.0):
        self.c.setStrokeGray(gray)
        self.c.setLineWidth(width)
        self.c.setDash(*(dash or ([], 0)))
        self.c.line(x1, self.h - y1, x2, self.h - y2)
        self.c.setDash([], 0)

    def rect(self, x, y, w, h, width=0.7, fill=None):
        self.c.setStrokeGray(0)
        self.c.setLineWidth(width)
        if fill is not None:
            self.c.setFillGray(fill)
        self.c.rect(x, self.h - y - h, w, h, stroke=1 if width else 0, fill=1 if fill is not None else 0)

    def new_page(self):
        self.c.showPage()
        self.number += 1

    def finish(self) -> bytes:
        self.c.save()
        return self.buffer.getvalue()


def cell_value(key: str, item: dict, index: int, numbers: str) -> str:
    if key == "n":
        return str(index + 1)
    if key == "sku":
        return f"АРТ-{1000 + index * 37 + len(item['name'])}"
    if key in ("name", "unit"):
        return item[key]
    if key == "quantity":
        return qty(item[key], numbers)
    return money(item[key], numbers)


def table(p: Page, x, y, cols, items, numbers, rules="grid", size=9.0, row_pad=5.0, split_after=None, top=60.0):
    """cols: (key, title, width, align). Returns the y below the last row."""
    total_w = sum(c[2] for c in cols)

    def draw_row(y, cells, bold, shade=None):
        wrapped = [p.wrap(s, c[2] - 8, size, bold) for s, c in zip(cells, cols)]
        for lines, c, s in zip(wrapped, cols, cells):
            assert all(p.width(l, size, bold) <= c[2] - 3 for l in lines), f"cell overflow: {s!r} in {c[0]}"
        height = max(len(w) for w in wrapped) * size * 1.25 + row_pad * 2
        if shade is not None:
            p.rect(x, y, total_w, height, width=0, fill=shade)
        left = x
        for lines, (_, _, w, align) in zip(wrapped, cols):
            if rules == "grid":
                p.rect(left, y, w, height, 0.6)
            anchor = left + (4 if align == "l" else w - 4 if align == "r" else w / 2)
            for k, line in enumerate(lines):
                p.text(anchor, y + row_pad + size * 0.9 + k * size * 1.25, line, size, bold, align)
            left += w
        if rules == "rows":
            p.line(x, y + height, x + total_w, y + height, 0.5)
        if rules == "dashed":
            p.line(x, y + height, x + total_w, y + height, 0.5, ([2, 2], 0))
        return y + height

    def header(y):
        if rules in ("rows", "dashed"):
            p.line(x, y, x + total_w, y, 1.2)
        return draw_row(y, [c[1] for c in cols], True, 0.9 if rules == "grid" else None)

    y = header(y)
    for i, item in enumerate(items):
        if split_after and i == split_after:
            p.text(x + total_w, y + 16, "Продовження таблиці на аркуші 2", 8.5, align="r")
            p.text(p.w / 2, p.h - 30, "Аркуш 1 з 2", 8.5, align="c")
            p.new_page()
            y = header(top)
        shade = 0.93 if rules == "none" and i % 2 == 0 else None
        y = draw_row(y, [cell_value(c[0], item, i, numbers) for c in cols], False, shade)
    return y


def vat_words(rate: Decimal) -> str:
    return f"{int(rate)}%"


def title_for(d: dict, invoice: str, delivery: str = "Видаткова накладна") -> str:
    return invoice if d["doc_type"] == "invoice" else delivery


def num(d: dict) -> str:
    # A missing number is printed as an empty blank, as on a half-filled form.
    return d["number"] or "________"


def code_label(code: str) -> str:
    return "ЄДРПОУ" if len(code) == 8 else "РНОКПП"


def totals_right(p: Page, rows, right, y, label_right, size=10.0, step=16.0) -> float:
    for i, (label, value) in enumerate(rows):
        bold = i == len(rows) - 1
        p.text(label_right, y, label, size, bold, "r")
        p.text(right, y, value, size, bold, "r")
        y += step
    return y


def signatures(p: Page, y, left_label, right_label, x1=45, x2=330):
    p.text(x1, y, f"{left_label} ____________________", 9.5)
    p.text(x2, y, f"{right_label} ____________________", 9.5)
    p.sign_at.append((p.number, x1 + 95, y - 6))
    p.stamp_at.append((p.number, x1 + 130, y - 12))


# ---------------------------------------------------------------- layouts


def layout_a(d: dict) -> Page:
    p = Page("arial")
    m = lambda v: money(v, "space")
    notice = title_for(d, "Увага! Рахунок дійсний протягом терміну оплати.",
                       "Увага! Претензії щодо кількості приймаються під час отримання.")
    y = p.para(40, 46, f"{notice} Телефон для довідок: {d['phone']}.", 510, 8, gray=0.25)
    y += 22
    title = title_for(d, "Рахунок на оплату")
    p.text(40, y, f"{title} № {num(d)} від {fmt_date(d['issue_date'], 'long')}", 14, True)
    p.line(40, y + 8, 555, y + 8, 1.8)
    y += 30
    for label, name, code, extra in (
        ("Постачальник:", d["supplier_name"], d["supplier_code"],
         f"IBAN {d['supplier_iban']} у {d['bank']}, {d['address']}, тел. {d['phone']}"),
        ("Покупець:", d["buyer_name"], d["buyer_code"], d["buyer_address"]),
    ):
        p.text(40, y, label, 10)
        p.text(130, y, name, 10, True)
        y = p.para(130, y + 14, f"Код за {code_label(code)} {code}", 420, 9.5)
        y = p.para(130, y, extra, 420, 9) + 8
    if d["due_date"]:
        p.text(40, y + 4, f"Оплатити до: {fmt_date(d['due_date'], 'long')}", 10, True)
        y += 20
    cols = [("n", "№", 26, "c"), ("name", "Товари (роботи, послуги)", 229, "l"), ("quantity", "Кількість", 58, "r"),
            ("unit", "Од.", 46, "c"), ("unit_price", "Ціна без ПДВ", 76, "r"), ("amount", "Сума без ПДВ", 80, "r")]
    y = table(p, 40, y + 6, cols, d["items"], "space") + 18
    rows = [("Разом:", m(d["subtotal"])), (f"Сума ПДВ {vat_words(d['vat_rate'])}:", m(d["vat_amount"])),
            ("Всього із ПДВ:", m(d["total"]))]
    y = totals_right(p, rows, 551, y, 465)
    p.text(40, y + 6, f"Всього найменувань {len(d['items'])}, на суму {m(d['total'])} грн", 9.5)
    y = p.para(40, y + 21, in_words(d["total"]), 510, 9.5, True)
    p.line(40, y + 2, 555, y + 2, 1.8)
    signatures(p, y + 36, "Відпустив" if d["doc_type"] != "invoice" else "Виписав(ла)",
               "Отримав(ла)" if d["doc_type"] != "invoice" else "Бухгалтер")
    return p


def layout_b(d: dict) -> Page:
    p = Page("times")
    m = lambda v: money(v, "plain")
    bottoms = []
    for x, label, name, code, address in (
        (40, "Постачальник", d["supplier_name"], d["supplier_code"], d["address"]),
        (315, "Покупець", d["buyer_name"], d["buyer_code"], d["buyer_address"]),
    ):
        p.text(x, 50, label, 9, gray=0.3)
        p.line(x, 55, x + 240, 55, 0.8)
        y = p.para(x, 70, name, 240, 11, True)
        y = p.para(x, y, f"{code_label(code)}: {code}", 240, 10)
        y = p.para(x, y, address, 240, 10)
        if x == 40:
            y = p.para(x, y, f"р/р {d['supplier_iban']}", 240, 10)
            y = p.para(x, y, f"Банк: {d['bank']}, МФО 999999", 240, 10)
        bottoms.append(y)
    y = max(bottoms) + 30
    p.text(p.w / 2, y, f"{title_for(d, 'РАХУНОК НА ОПЛАТУ', 'ВИДАТКОВА НАКЛАДНА')} № {num(d)}", 15, True, "c")
    p.text(p.w / 2, y + 17, f"від {fmt_date(d['issue_date'], 'dotted')}", 11, align="c")
    y += 36
    if d["due_date"]:
        p.text(40, y, f"Термін оплати: {fmt_date(d['due_date'], 'dotted')}", 10.5)
        y += 14
    cols = [("n", "№", 28, "l"), ("name", "Найменування", 232, "l"), ("unit", "Од. вим.", 48, "c"),
            ("quantity", "К-сть", 52, "r"), ("unit_price", "Ціна, UAH", 72, "r"), ("amount", "Вартість, UAH", 83, "r")]
    y = table(p, 40, y + 6, cols, d["items"], "plain", "rows", 10) + 24
    for label, value in (("Разом без ПДВ:", d["subtotal"]), (f"ПДВ {vat_words(d['vat_rate'])}:", d["vat_amount"]),
                         ("До сплати з ПДВ:", d["total"])):
        p.text(300, y, label, 11, label.startswith("До"))
        p.text(470, y, f"{m(value)} UAH", 11, label.startswith("До"), "r")
        y += 17
    y = p.para(40, y + 10, f"Сума прописом: {in_words(d['total'])}.", 510, 10)
    signatures(p, y + 40, "Керівник", "Одержав")
    return p


def layout_c(d: dict) -> Page:
    p = Page("verdana")
    m = lambda v: money(v, "apos")
    p.text(40, 62, title_for(d, "РАХУНОК-ФАКТУРА", "ВИДАТКОВА НАКЛАДНА"), 15, True)
    p.rect(375, 40, 180, 40)
    p.line(375, 60, 555, 60)
    p.line(435, 40, 435, 80)
    p.text(381, 54, "Номер", 8.5)
    p.text(381, 74, "Дата", 8.5)
    p.text(441, 54, num(d), 9.5, True)
    p.text(441, 74, fmt_date(d["issue_date"], "slash"), 9.5, True)
    y = 100
    parties = [("Виконавець" if d["doc_type"] == "invoice" else "Постачальник", d["supplier_name"], d["supplier_code"],
                f"IBAN: {d['supplier_iban']}; тел.: {d['phone']}"),
               ("Платник", d["buyer_name"], d["buyer_code"], f"Адреса: {d['buyer_address']}")]
    for label, name, code, extra in parties:
        p.rect(40, y, 515, 52)
        p.text(48, y + 16, f"{label}: {name}", 9.5, True)
        p.text(48, y + 31, f"Ідентифікаційний код ({code_label(code)}) {code}", 8.5)
        p.text(48, y + 44, extra, 8.5)
        y += 60
    cols = [("name", "Опис", 225, "l"), ("quantity", "Кільк.", 55, "r"), ("unit", "Од.", 55, "c"),
            ("unit_price", "Ціна, ₴", 85, "r"), ("amount", "Сума, ₴", 95, "r")]
    y = table(p, 40, y + 8, cols, d["items"], "apos", "grid", 8.8)
    rate = "Без ПДВ" if d["vat_rate"] == 0 else f"ПДВ {vat_words(d['vat_rate'])}"
    for label, value in (("Всього без ПДВ", m(d["subtotal"]) + " ₴"),
                         (rate, "—" if d["vat_rate"] == 0 else m(d["vat_amount"]) + " ₴"),
                         ("УСЬОГО ДО ОПЛАТИ", m(d["total"]) + " ₴")):
        p.rect(40, y, 420, 18)
        p.rect(460, y, 95, 18)
        p.text(455, y + 13, label, 9, True, "r")
        p.text(551, y + 13, value, 9, True, "r")
        y += 18
    y = p.para(40, y + 22, in_words(d["total"]), 510, 9)
    signatures(p, y + 34, "Склав", "Прийняв", x2=340)
    return p


def layout_d(d: dict) -> Page:
    p = Page("tahoma")
    m = lambda v: money(v, "space")
    p.rect(40, 34, 515, 4, width=0, fill=0.2)
    p.text(40, 66, f"{title_for(d, 'Рахунок-фактура')} №{num(d)}", 16, True)
    p.text(555, 66, f"Дата: {fmt_date(d['issue_date'], 'long_bare')}", 10.5, align="r")
    y = 96
    rows = [("Продавець", d["supplier_name"]), ("Код продавця", d["supplier_code"]),
            ("Рахунок продавця", d["supplier_iban"]), ("Одержувач", d["buyer_name"]),
            ("Код одержувача", d["buyer_code"]), ("Адреса доставки", d["buyer_address"])]
    for label, value in rows:
        p.text(40, y, label, 9.5, gray=0.35)
        p.text(175, y, value, 10, label in ("Продавець", "Одержувач"))
        y += 17
    cols = [("n", "№", 24, "c"), ("sku", "Артикул", 62, "l"), ("name", "Товар", 186, "l"),
            ("quantity", "Кількість", 58, "r"), ("unit", "Од.", 40, "c"), ("unit_price", "Ціна", 68, "r"),
            ("amount", "Сума", 77, "r")]
    y = table(p, 40, y + 8, cols, d["items"], "space", "none", 9.2) + 20
    rows = [("Сума без ПДВ, грн", m(d["subtotal"])), (f"ПДВ ({vat_words(d['vat_rate'])}), грн", m(d["vat_amount"])),
            ("Разом до сплати, грн", m(d["total"]))]
    y = totals_right(p, rows, 551, y, 450, 10.5, 18)
    y = p.para(40, y + 12, f"Сума словами: {in_words(d['total'])}", 510, 9.5)
    signatures(p, y + 40, "Відвантажив", "Прийняв")
    return p


def layout_e(d: dict) -> Page:
    p = Page("georgia")
    m = lambda v: money(v, "space")
    p.text(p.w / 2, 55, f"{title_for(d, 'Рахунок-фактура')} № {num(d)}", 14, True, "c")
    p.text(p.w / 2, 73, f"складено {fmt_date(d['issue_date'], 'dotted')}", 10, align="c")
    y = 102
    y = p.para(45, y, f"Постачальник: {d['supplier_name']}, код {code_label(d['supplier_code'])} "
                      f"{d['supplier_code']}, {d['address']}", 505, 10)
    y = p.para(45, y, f"Поточний рахунок: {d['supplier_iban']} в {d['bank']}", 505, 9.5)
    y = p.para(45, y + 8, f"Платник: {d['buyer_name']}, код {code_label(d['buyer_code'])} {d['buyer_code']}, "
                          f"{d['buyer_address']}", 505, 10)
    y = p.para(45, y + 8, f"Підстава: договір № {len(d['items']) * 13 + 4} від 12.01.2026. Тел. {d['phone']}", 505, 9, gray=0.2)
    cols = [("name", "Назва товару / послуги", 228, "l"), ("unit", "Одиниця", 58, "c"),
            ("unit_price", "Ціна, грн", 76, "r"), ("quantity", "Кількість", 66, "r"), ("amount", "Сума, грн", 82, "r")]
    y = table(p, 45, y + 6, cols, d["items"], "space", "grid", 9) + 20
    rows = [("Підсумок", m(d["subtotal"]) + " грн"),
            (f"Податок на додану вартість (ПДВ) {vat_words(d['vat_rate'])}", m(d["vat_amount"]) + " грн"),
            ("Загальна сума", m(d["total"]) + " грн")]
    y = totals_right(p, rows, 551, y, 440, 10)
    y = p.para(45, y + 10, f"{in_words(d['total'])}.", 500, 10)
    signatures(p, y + 40, "Директор", "Гол. бухгалтер", 45, 320)
    return p


def layout_f(d: dict) -> Page:
    p = Page("arial")
    m = lambda v: money(v, "space")
    p.text(p.w / 2, 48, d["supplier_name"], 15, True, "c")
    p.text(p.w / 2, 63, f"{d['address']} · {d['phone']}", 8.5, align="c")
    p.text(p.w / 2, 76, f"{code_label(d['supplier_code'])} {d['supplier_code']} · {d['supplier_iban']}", 9, align="c")
    p.line(40, 86, 555, 86, 2.5)
    p.text(40, 112, title_for(d, "Рахунок", "Накладна видаткова"), 20, True)
    p.text(40, 130, f"№ {num(d)}  ·  {fmt_date(d['issue_date'], 'dotted')}", 11)
    p.text(40, 154, f"Платник: {d['buyer_name']}", 10, True)
    p.text(40, 169, f"{code_label(d['buyer_code'])} платника: {d['buyer_code']}", 9.5)
    if d["due_date"]:
        p.text(40, 184, f"Сплатити не пізніше {fmt_date(d['due_date'], 'dotted')}", 9.5)
    # summary box comes before the items
    p.rect(330, 196, 225, 68, 1.2)
    rate = "Без ПДВ" if d["vat_rate"] == 0 else f"у т. ч. ПДВ {vat_words(d['vat_rate'])}"
    p.text(338, 213, "Нетто", 10)
    p.text(547, 213, m(d["subtotal"]), 10, align="r")
    p.text(338, 231, rate, 10)
    p.text(547, 231, "—" if d["vat_rate"] == 0 else m(d["vat_amount"]), 10, align="r")
    p.text(338, 253, "ДО СПЛАТИ, грн", 11, True)
    p.text(547, 253, m(d["total"]), 12, True, "r")
    cols = [("name", "Позиція", 245, "l"), ("unit_price", "Ціна", 85, "r"), ("unit", "Вим.", 55, "c"),
            ("quantity", "Обсяг", 50, "r"), ("amount", "Вартість", 80, "r")]
    y = table(p, 40, 282, cols, d["items"], "space", "rows", 9.5, 7)
    y = p.para(40, y + 22, f"Прописом: {in_words(d['total'])}", 510, 9.5)
    signatures(p, y + 45, "Відповідальна особа", "Отримано", x2=345)
    return p


def layout_g(d: dict) -> Page:
    p = Page("times", (842.0, 595.0))
    m = lambda v: money(v, "apos")
    p.text(40, 48, f"{title_for(d, 'Рахунок-фактура')} {num(d)} від {fmt_date(d['issue_date'], 'long')}", 15, True)
    bottoms = []
    for x, label, name, code, extra in (
        (40, "Покупець", d["buyer_name"], d["buyer_code"], d["buyer_address"]),
        (450, "Продавець", d["supplier_name"], d["supplier_code"], f"IBAN {d['supplier_iban']}"),
    ):
        p.text(x, 80, f"{label}:", 10, True)
        y = p.para(x, 95, name, 340, 11.5)
        y = p.para(x, y, f"код {code_label(code)} — {code}", 340, 10)
        bottoms.append(p.para(x, y, extra, 340, 10))
    cols = [("n", "з/п", 34, "c"), ("name", "Предмет поставки", 330, "l"), ("unit", "Од.", 60, "c"),
            ("quantity", "Кількість", 80, "r"), ("unit_price", "Ціна за од., грн", 115, "r"),
            ("amount", "Разом, грн", 143, "r")]
    y = table(p, 40, max(bottoms) + 8, cols, d["items"], "apos", "grid", 10, 4) + 20
    p.text(40, y, in_words(d["total"]), 10)
    rows = [("Вартість без податку:", m(d["subtotal"])), (f"ПДВ {vat_words(d['vat_rate'])}:", m(d["vat_amount"])),
            ("Сума з податком:", m(d["total"]))]
    y = totals_right(p, rows, 798, y + 18, 660, 11)
    signatures(p, y + 24, "Від постачальника", "Від покупця", 40, 480)
    return p


def layout_h(d: dict) -> Page:
    p = Page("courier")
    m = lambda v: money(v, "plain")
    multi = d["multipage"]
    p.text(45, 52, f"{title_for(d, 'РАХУНОК')} N {num(d)}".replace(" N ", " № "), 14, True)
    p.text(45, 70, f"Дата складання: {fmt_date(d['issue_date'], 'slash')}", 10)
    y = 84
    p.line(45, y, 550, y, 0.8, ([4, 3], 0))
    y += 18
    for label, name, code, extra in (
        ("Виконавець", d["supplier_name"], d["supplier_code"], f"IBAN {d['supplier_iban']}"),
        ("Замовник", d["buyer_name"], d["buyer_code"], d["buyer_address"]),
    ):
        p.text(45, y, label.upper(), 10, True)
        y = p.para(140, y, name, 405, 10)
        y = p.para(140, y, f"{code_label(code)} {code}", 405, 10)
        y = p.para(140, y, extra, 405, 9.5) + 8
    if d["due_date"]:
        p.text(45, y, f"Оплата до {fmt_date(d['due_date'], 'slash')} включно", 10, True)
        y += 16
    if multi:
        for clause in (
            "Умови постачання: товар відпускається зі складу постачальника після зарахування коштів на "
            "поточний рахунок. Доставка здійснюється транспортом замовника протягом п’яти робочих днів.",
            "Претензії щодо кількості та зовнішнього вигляду приймаються під час отримання. Повернення "
            "неушкодженого товару можливе протягом чотирнадцяти днів за письмовою заявою замовника.",
            f"Контактний телефон складу: {d['phone']}. Пропуск на територію оформлюється заздалегідь.",
        ):
            y = p.para(45, y + 8, clause, 505, 9.5)
        y += 14
    cols = [("n", "№", 26, "l"), ("name", "Найменування", 209, "l"), ("quantity", "Кіл-ть", 54, "r"),
            ("unit", "Од.", 46, "c"), ("unit_price", "Ціна", 80, "r"), ("amount", "Сума", 90, "r")]
    y = table(p, 45, y + 6, cols, d["items"], "plain", "dashed", 9.5, 11 if multi else 5,
              split_after=5 if multi else None) + 22
    rate = "Без ПДВ" if d["vat_rate"] == 0 else f"ПДВ {vat_words(d['vat_rate'])}"
    rows = [("Вартість без ПДВ, UAH:", m(d["subtotal"])),
            (rate + ":", "0.00" if d["vat_rate"] == 0 else m(d["vat_amount"])),
            ("ВСЬОГО, UAH:", m(d["total"]))]
    y = totals_right(p, rows, 548, y, 440, 10.5)
    y = p.para(45, y + 14, in_words(d["total"]), 505, 10)
    signatures(p, y + 40, "Виконав", "Замовник")
    if multi:
        p.text(p.w / 2, p.h - 30, "Аркуш 2 з 2", 8.5, align="c")
    return p


def layout_x(d: dict) -> Page:
    """Not an invoice: a reconciliation statement."""
    p = Page("times")
    p.text(p.w / 2, 60, "АКТ ЗВІРКИ", 15, True, "c")
    p.text(p.w / 2, 78, f"взаємних розрахунків станом на {fmt_date(d['issue_date'], 'long')}", 11, align="c")
    y = p.para(45, 115, f"Ми, що нижче підписалися, {d['supplier_name']} (ЄДРПОУ {d['supplier_code']}) з однієї "
                        f"сторони та {d['buyer_name']} (ЄДРПОУ {d['buyer_code']}) з іншої сторони, склали цей акт "
                        "про те, що стан взаємних розрахунків за даними обліку такий:", 505, 11)
    rows = [("01.07.2026", "Сальдо початкове", "0,00", "0,00"), ("14.07.2026", "Відвантаження", "12 300,00", "0,00"),
            ("22.07.2026", "Оплата", "0,00", "12 300,00"), ("19.08.2026", "Відвантаження", "18 450,00", "0,00")]
    y += 16
    widths = (90, 215, 100, 100)
    for i, row in enumerate([("Дата", "Операція", "Дебет, грн", "Кредит, грн"), *rows]):
        x = 45
        for value, w in zip(row, widths):
            p.rect(x, y, w, 20)
            p.text(x + 5, y + 14, value, 10, i == 0)
            x += w
        y += 20
    y = p.para(45, y + 24, f"Заборгованість на користь {d['supplier_name']} становить "
                           f"{money(d['total'], 'space')} грн ({in_words(d['total']).lower()}).", 505, 11)
    signatures(p, y + 60, "Від першої сторони", "Від другої сторони")
    return p


LAYOUTS = {k: globals()[f"layout_{k}"] for k in "abcdefghx"}

# ---------------------------------------------------------------- scanning

SCANS = {  # decent scans
    "d4": dict(dpi=170, angle=0.5, noise=4, blur=0.3, quality=85),
    "d6": dict(dpi=180, angle=-0.4, noise=3, blur=0.3, stamp=True),
    "d8": dict(dpi=165, angle=0.7, noise=5, blur=0.4, quality=80, sign=True),
    "t9": dict(dpi=175, angle=-0.6, noise=4, blur=0.3, quality=82, stamp=True),
    "t10": dict(dpi=160, angle=0.3, noise=3, blur=0.3, sign=True),
    "t11": dict(dpi=165, angle=-0.5, noise=4, blur=0.35, quality=82, sign=True),
    "t12": dict(dpi=170, angle=0.8, noise=4, blur=0.3, gray=True),
    "t13": dict(dpi=180, angle=-0.3, noise=3, blur=0.3, quality=85, stamp=True, sign=True),
}
BAD = {
    "d5": dict(dpi=110, angle=-2.6, noise=13, blur=0.7, quality=38, shadow=0.35, gray=True),
    "d7": dict(dpi=105, angle=3.1, noise=11, blur=0.6, quality=42, contrast=0.62, stamp=True),
    "d9": dict(dpi=100, angle=-1.6, noise=9, blur=0.7, quality=45, shadow=0.45, sign=True, stamp=True),
    "t14": dict(dpi=115, angle=2.2, noise=15, blur=0.8, quality=35, contrast=0.55, gray=True),
    "t15": dict(dpi=110, angle=-3.4, noise=8, blur=0.7, quality=40, shadow=0.4, stamp=True),
    "t16": dict(dpi=105, angle=1.4, noise=12, blur=0.55, quality=36, shadow=0.3, contrast=0.7),
    "t17": dict(dpi=110, angle=1.9, noise=10, blur=0.7, quality=45, flip=True, stamp=True, gray=True),
    "t18": dict(dpi=100, angle=-3.8, noise=7, blur=0.6, quality=48, contrast=0.6, sign=True),
    "t19": dict(dpi=105, angle=2.8, noise=12, blur=0.75, quality=38, shadow=0.5, sign=True),
    "t20": dict(dpi=120, angle=-2.1, noise=16, blur=0.9, quality=30, contrast=0.68, stamp=True),
}


def draw_stamp(img: Image.Image, x: float, y: float, dpi: int, rng: random.Random) -> Image.Image:
    r = int(dpi * 0.55)
    layer = Image.new("RGB", (2 * r + 4, 2 * r + 4), "white")
    d = ImageDraw.Draw(layer)
    ink = (105, 115, 205)
    c = r + 2
    for radius, width in ((r, max(2, dpi // 45)), (int(r * 0.66), max(1, dpi // 90))):
        d.ellipse([c - radius, c - radius, c + radius, c + radius], outline=ink, width=width)
    font = ImageFont.truetype(str(font_path("Arial Bold.ttf")), max(9, int(r * 0.17)))
    ring = "УКРАЇНА * НАВЧАЛЬНИЙ ЗРАЗОК * ВИГАДАНО * "
    for i, ch in enumerate(ring):
        a = 2 * math.pi * i / len(ring)
        glyph = Image.new("L", (font.size * 2, font.size * 2), 0)
        ImageDraw.Draw(glyph).text((font.size, font.size), ch, font=font, fill=255, anchor="mm")
        glyph = glyph.rotate(-math.degrees(a), resample=Image.BICUBIC)
        pos = (int(c + math.sin(a) * r * 0.83 - font.size), int(c - math.cos(a) * r * 0.83 - font.size))
        layer.paste(ink, pos, glyph)
    d.text((c, c), "ДЛЯ\nДОКУМЕНТІВ", font=font, fill=ink, anchor="mm", align="center")
    layer = layer.rotate(rng.uniform(-25, 25), resample=Image.BICUBIC, fillcolor="white")
    full = Image.new("RGB", img.size, "white")
    full.paste(layer, (int(x - c), int(y - c)))
    return ImageChops.multiply(img, full)


def draw_signature(img: Image.Image, x: float, y: float, dpi: int, rng: random.Random) -> Image.Image:
    full = Image.new("RGB", img.size, "white")
    d = ImageDraw.Draw(full)
    unit = dpi / 72
    anchors = [(x + i * 9 * unit + rng.uniform(-6, 6) * unit, y + rng.uniform(-14, 12) * unit) for i in range(10)]
    points = []
    for i in range(1, len(anchors) - 2):  # Catmull-Rom spline through the anchors
        p0, p1, p2, p3 = anchors[i - 1: i + 3]
        for step in range(20):
            t = step / 20
            points.append(tuple(
                0.5 * (2 * p1[k] + (p2[k] - p0[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t * t
                       + (3 * p1[k] - p0[k] - 3 * p2[k] + p3[k]) * t ** 3)
                for k in (0, 1)))
    d.line(points, fill=(40, 50, 140), width=max(2, int(1.1 * unit)), joint="curve")
    return ImageChops.multiply(img, full)


def scan(pdf: bytes, page: Page, key: str, params: dict) -> list[Image.Image]:
    rng = random.Random(f"{SEED}:scan:{key}")
    noise_rng = np.random.default_rng(rng.randrange(2**32))
    dpi = params["dpi"]
    images = []
    document = pdfium.PdfDocument(pdf)
    for number in range(len(document)):
        img = document[number].render(scale=dpi / 72).to_pil().convert("RGB")
        k = dpi / 72
        if params.get("stamp"):
            for pg, x, y in page.stamp_at:
                if pg == number:
                    img = draw_stamp(img, x * k, y * k, dpi, rng)
        if params.get("sign"):
            for pg, x, y in page.sign_at:
                if pg == number:
                    img = draw_signature(img, x * k, y * k, dpi, rng)
        if params.get("gray"):
            img = img.convert("L").convert("RGB")
        angle = params["angle"] * (1 if number == 0 else -0.6)
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(236, 236, 233))
        img = img.filter(ImageFilter.GaussianBlur(params["blur"]))
        data = np.asarray(img).astype(np.float32)
        height, width = data.shape[:2]
        contrast = params.get("contrast", 0.95)
        data = 244 - (255 - data) * contrast  # paper is never pure white
        if params.get("shadow"):
            yy, xx = np.mgrid[0:height, 0:width]
            ramp = np.clip((xx / width) * 0.8 + (yy / height) * 0.5 - 0.3, 0, 1)
            data *= (1 - params["shadow"] * ramp)[..., None]
        data += noise_rng.normal(0, params["noise"], (height, width))[..., None]
        img = Image.fromarray(np.clip(data, 0, 255).astype(np.uint8))
        if params.get("flip"):
            img = img.rotate(180)
        images.append(img)
    return images


def jpeg(img: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def encode(images: list[Image.Image], fmt: str, params: dict) -> bytes:
    quality = params.get("quality", 85)
    if fmt == "jpg":
        assert len(images) == 1
        return jpeg(images[0], quality)
    if fmt == "png":
        assert len(images) == 1
        img = images[0]
        if "quality" in params:  # JPEG artefacts survive the PNG re-save
            img = Image.open(io.BytesIO(jpeg(img, quality)))
        if params.get("gray"):
            img = img.convert("L")
        buffer = io.BytesIO()
        img.save(buffer, "PNG", optimize=True)
        return buffer.getvalue()
    buffer = io.BytesIO()
    canvas = Canvas(buffer, invariant=1)
    for img in images:
        size = (img.width * 72 / params["dpi"], img.height * 72 / params["dpi"])
        canvas.setPageSize(size)
        canvas.drawImage(ImageReader(io.BytesIO(jpeg(img, quality))), 0, 0, *size)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


# ---------------------------------------------------------------- ground truth and checks

FIELDS = ("doc_type", "number", "issue_date", "due_date", "supplier_name", "supplier_code", "supplier_iban",
          "buyer_name", "buyer_code", "currency", "items", "subtotal", "vat_rate", "vat_amount", "total")
DEFECT_ISSUES = {
    "total": IssueCode.TOTAL_MISMATCH, "line": IssueCode.LINE_AMOUNT_MISMATCH, "vat": IssueCode.VAT_MISMATCH,
    "dates": IssueCode.DATE_ORDER, "number": IssueCode.MISSING_FIELD, "code": IssueCode.BAD_CODE,
    "semantic": IssueCode.DUPLICATE, "other": IssueCode.UNSUPPORTED_TYPE,
}


def intrinsic_issues(doc: Document) -> set[IssueCode]:
    """Independent re-check of what is printed, so ground truth cannot drift from the pages."""
    found = set()
    if doc.doc_type == "other":
        return {IssueCode.UNSUPPORTED_TYPE}
    if not doc.number:
        found.add(IssueCode.MISSING_FIELD)
    if any(half_up(i.quantity * i.unit_price) != i.amount for i in doc.items):
        found.add(IssueCode.LINE_AMOUNT_MISMATCH)
    if sum(i.amount for i in doc.items) != doc.subtotal:
        found.add(IssueCode.ITEMS_SUM_MISMATCH)
    if half_up(doc.subtotal * doc.vat_rate / 100) != doc.vat_amount:
        found.add(IssueCode.VAT_MISMATCH)
    if doc.subtotal + doc.vat_amount != doc.total:
        found.add(IssueCode.TOTAL_MISMATCH)
    if doc.due_date and doc.due_date < doc.issue_date:
        found.add(IssueCode.DATE_ORDER)
    for code in (doc.supplier_code, doc.buyer_code):
        if not (valid_edrpou(code) if len(code) == 8 else valid_rnokpp(code)):
            found.add(IssueCode.BAD_CODE)
    if not valid_iban_ua(doc.supplier_iban):
        found.add(IssueCode.BAD_IBAN)
    assert date(2026, 9, 1) <= doc.issue_date <= date(2026, 12, 15)
    return found


def main() -> None:
    register_fonts()
    built: dict[str, dict] = {}
    for index, spec in enumerate(SPECS):
        key, split, quality, layout, fmt, *_, defect = spec
        kind, _, source = (defect or "").partition(":")
        if kind == "copy":
            built[key] = {**built[source], "spec": spec, "source": source}
            continue
        content = built[source]["content"] if kind == "semantic" else make_content(index, spec)
        page = LAYOUTS[content["layout"]](content)
        pdf = page.finish()
        if quality == "digital":
            data = pdf
        else:
            params = (SCANS if quality == "scan" else BAD)[key]
            data = encode(scan(pdf, page, key, params), fmt, params)
        built[key] = {"spec": spec, "content": content, "data": data, "source": source or None}

    # Neutral shuffled names; a duplicate always sorts after its original.
    order = [s[0] for s in SPECS]
    random.Random(f"{SEED}:names").shuffle(order)
    for spec in SPECS:
        kind, _, source = (spec[-1] or "").partition(":")
        if source:
            i, j = order.index(spec[0]), order.index(source)
            if i < j:
                order[i], order[j] = order[j], order[i]

    SAMPLES.mkdir(parents=True, exist_ok=True)
    for old in SAMPLES.glob("doc_*"):
        old.unlink()

    records = []
    for position, key in enumerate(order, 1):
        item = built[key]
        _, split, quality, layout, fmt, *_, defect = item["spec"]
        kind = (defect or "").partition(":")[0]
        name = f"doc_{position:03d}.{fmt}"
        (SAMPLES / name).write_bytes(item["data"])
        document = Document.model_validate({f: item["content"][f] for f in FIELDS})
        expected_issue = DEFECT_ISSUES.get(kind)
        printed = intrinsic_issues(document)
        assert printed == (set() if kind in ("semantic", "copy") or expected_issue is None else {expected_issue}), (key, printed)
        status = "duplicate_file" if kind == "copy" else "review" if expected_issue else "accepted"
        records.append({
            "file": name, "split": split, "quality": quality,
            "layout": "statement" if layout == "x" else f"layout_{layout}",
            "expected": document.model_dump(mode="json"), "expected_status": status,
            "expected_issues": [expected_issue.value] if expected_issue else [],
        })

    check_set(records, built)
    note = ("Fully synthetic data: every company, person, code, IBAN and amount is invented. "
            "Values are what is printed on the page, including seeded errors.")
    TRUTH.write_text(json.dumps({"note": note, "documents": records}, ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")
    print(f"{len(records)} files, all checks passed")


def check_set(records: list[dict], built: dict) -> None:
    count = lambda **kv: sum(all(r[k] == v for k, v in kv.items()) for r in records)
    assert len(records) == 30
    assert [count(quality=q) for q in ("digital", "scan", "bad_scan")] == [12, 8, 10]
    assert [count(split="dev"), count(split="test")] == [10, 20]
    assert all(count(split=s, quality=q) for s in ("dev", "test") for q in ("digital", "scan", "bad_scan"))
    dev = {r["layout"] for r in records if r["split"] == "dev"}
    test = {r["layout"] for r in records if r["split"] == "test"}
    assert len(test - dev - {"statement"}) >= 2
    assert sum(r["expected_status"] == "accepted" for r in records) == 21
    assert all(1 <= len(r["expected"]["items"]) <= 9 for r in records if r["expected"]["doc_type"] != "other")
    by_data: dict[bytes, list[str]] = {}
    for r in sorted(records, key=lambda r: r["file"]):
        by_data.setdefault((SAMPLES / r["file"]).read_bytes(), []).append(r["expected_status"])
    assert [v for v in by_data.values() if len(v) > 1] == [["accepted", "duplicate_file"]]
    seen = set()
    for r in sorted(records, key=lambda r: r["file"]):
        e = r["expected"]
        identity = (e["supplier_code"], e["number"], e["doc_type"])
        if r["expected_status"] == "duplicate_file" or not e["number"]:
            continue
        assert (identity in seen) == ("duplicate" in r["expected_issues"]), r["file"]
        seen.add(identity)
    pages = sorted(len(pdfium.PdfDocument(b["data"])) for b in built.values() if b["spec"][4] == "pdf")
    assert pages.count(2) == 1 and pages[-1] == 2


if __name__ == "__main__":
    main()
