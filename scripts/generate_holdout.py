"""Generator of the sealed holdout set: 18 synthetic Ukrainian documents on layouts of their own.

Everything here is fictional. The set was built without looking at the extractors or the
validation rules and is meant to be measured once. Do not tune anything on it.

    PYTHONPATH=src python scripts/generate_holdout.py [output folder, default data/holdout]
"""

# ruff: noqa: E501  (layout and photo tables read better on one line)
from __future__ import annotations

import argparse
import io
import json
import math
import random
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from generate_dataset import MONTHS, Page, edrpou, font_path, half_up, iban, in_words, rnokpp
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from docflow.checksums import valid_edrpou
from docflow.schema import Document

SEED = "holdout-2026"
D = Decimal

FAMILIES = {
    "narrow": ("Arial Narrow.ttf", "Arial Narrow Bold.ttf"),
    "treb": ("Trebuchet MS.ttf", "Trebuchet MS Bold.ttf"),
    "sans": ("Arial.ttf", "Arial Bold.ttf"),
    "serif": ("Times New Roman.ttf", "Times New Roman Bold.ttf"),
    "micro": ("Microsoft Sans Serif.ttf", "Arial Bold.ttf"),
    "hand": ("Comic Sans MS.ttf", "Comic Sans MS Bold.ttf"),
    "verd": ("Verdana.ttf", "Verdana Bold.ttf"),
}

# ---------------------------------------------------------------- formatting


def grouped(v: Decimal, sep: str = " ", point: str = ",") -> str:
    return f"{v:,.2f}".replace(",", "\0").replace(".", point).replace("\0", sep)


def plain_qty(v: Decimal, places: int | None = None) -> str:
    text = f"{v:.{places}f}" if places is not None else format(v.normalize(), "f")
    return text.replace(".", ",")


def long_date(d: date, tail: str = " р.") -> str:
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}{tail}"


def quoted_date(d: date) -> str:
    return f"«{d.day:02d}» {MONTHS[d.month - 1]} {d.year} року"


def dotted(d: date) -> str:
    return d.strftime("%d.%m.%Y")


def spaced(text: str, n: int = 4) -> str:
    return " ".join(text[i:i + n] for i in range(0, len(text), n))


# ---------------------------------------------------------------- parties and goods (all fictional)

PARTIES = {
    # key: (printed name, short name for the stamp, address, bank)
    "ravlyk": ("ТОВ «Дубовий Равлик Трейд»", "Дубовий Равлик Трейд", "18002, м. Черкаси, вул. Равликова, буд. 14, оф. 3", "АТ «ПОДІЛЬМРІЯБАНК»"),
    "astro": ("ТОВАРИСТВО З ОБМЕЖЕНОЮ ВІДПОВІДАЛЬНІСТЮ «ГРЕЧАНИЙ АСТРОНАВТ»", "Гречаний Астронавт", "79019, м. Львів, вул. Космічних Пирогів, 7", "АТ «ЛЕЛЕКАКРЕДИТ БАНК»"),
    "soroka": ("ТОВ «Сорока-Електромонтаж Плюс»", "Сорока-Електромонтаж", "21021, м. Вінниця, пров. Сорочий, 5-А", "АТ «ЛЕЛЕКАКРЕДИТ БАНК»"),
    "lyzhka": ("ПП «Кругла Ложка»", "Кругла Ложка", "36014, м. Полтава, вул. Галушкова, 120", "АТ «ПОДІЛЬМРІЯБАНК»"),
    "khmara": ("ТОВ «Хмаровоз Логістика»", "Хмаровоз Логістика", "49044, м. Дніпро, вул. Хмарна, 33, корп. 2", "АТ «БАНК ТРИ СОМИ»"),
    "kavun": ("ТОВ «Кавуновий Експрес»", "Кавуновий Експрес", "73000, м. Херсон, вул. Смугаста, 8", "АТ «БАНК ТРИ СОМИ»"),
    "med": ("ТОВ «Добрий Подорожник Мед»", "Добрий Подорожник", "61058, м. Харків, вул. Лікувальних Трав, 21", "АТ «ЛЕЛЕКАКРЕДИТ БАНК»"),
    "mebli": ("ПП «Три Табуретки»", "Три Табуретки", "33028, м. Рівне, вул. Стільцева, 3", "АТ «ПОДІЛЬМРІЯБАНК»"),
    "kit": ("ТОВ «Цифровий Кіт Солюшнз»", "Цифровий Кіт", "04071, м. Київ, вул. Котяча, 9, оф. 41", "АТ «БАНК ТРИ СОМИ»"),
    "hotel": ("ТОВ «Готель «Сонна Видра»", "Сонна Видра", "88000, м. Ужгород, наб. Видрина, 2", "АТ «ЛЕЛЕКАКРЕДИТ БАНК»"),
    "school": ("Приватний заклад «Ліцей «Рудий Їжак»", "Рудий Їжак", "76018, м. Івано-Франківськ, вул. Їжакова, 16", "АТ «ПОДІЛЬМРІЯБАНК»"),
    "zavod": ("ПрАТ «Завод Крилатих Гайок»", "Завод Крилатих Гайок", "69005, м. Запоріжжя, вул. Різьбова, 77", "АТ «БАНК ТРИ СОМИ»"),
    "fop1": ("ФОП Хмароплет Оксана Дмитрівна", "Хмароплет О. Д.", "43016, м. Луцьк, вул. Ниткова, 4, кв. 12", "АТ «БАНК ТРИ СОМИ»"),
    "fop2": ("ФОП Тихосніг Юрій Остапович", "Тихосніг Ю. О.", "10014, м. Житомир, вул. Заметільна, 25", "АТ «ЛЕЛЕКАКРЕДИТ БАНК»"),
    "fop3": ("Фізична особа-підприємець Борщівник Ганна Левківна", "Борщівник Г. Л.", "58002, м. Чернівці, вул. Бурякова, 11", "АТ «ПОДІЛЬМРІЯБАНК»"),
}


def party(key: str) -> dict:
    name, short, address, bank = PARTIES[key]
    rng = random.Random(f"{SEED}:party:{key}")
    person = key.startswith("fop")
    return {
        "name": name, "short": short, "address": address, "bank": bank, "person": person,
        "code": rnokpp(rng) if person else edrpou(rng), "iban": iban(rng),
        "vat_id": "99" + "".join(rng.choice("0123456789") for _ in range(10)),
        "phone": f"+380 (00) {rng.randrange(200, 999)}-{rng.randrange(10, 99)}-{rng.randrange(10, 99)}",
    }


# name | unit | price | quantity | УКТЗЕД
GOODS = {
    "electro": """Кабель ВВГ-Пнг 3х1,5 (бухта 100 м) | бухта | 2486.50 | 3 | 8544499100
Автоматичний вимикач 1P C16 4,5 кА | шт. | 98.40 | 24 | 8536201000
Розетка подвійна із заземленням, біла | шт. | 127.75 | 36 | 8536699000
Коробка розподільча 100х100х50 IP55 | шт. | 64.20 | 18 | 8538909900
Гофротруба ПВХ d20 з протяжкою | м | 9.85 | 250 | 3917329900
Світильник LED накладний 18 Вт 4000K | шт. | 312.60 | 14 | 9405119000
Стрічка ізоляційна 19 мм х 20 м, синя | рул. | 38.90 | 30 | 3919108000
Клема з’єднувальна на 3 дроти (уп. 50 шт.) | упак. | 415.00 | 4 | 8536901000""",
    "horeca": """Серветка паперова 33х33 двошарова, 200 шт. | пач. | 74.50 | 40 | 4818309000
Стакан паперовий 250 мл, крафт | шт. | 1.90 | 1500 | 4823690000
Кришка для стакана d80, чорна | шт. | 0.90 | 1500 | 3923501000
Мийний засіб для посуду, каністра 5 л | кан. | 238.00 | 6 | 3402900000
Рукавички нітрилові M, 100 шт. | упак. | 186.40 | 12 | 4015190000
Пакет для сміття 120 л, 10 шт. | рул. | 57.30 | 25 | 3923210000
Плівка харчова 45 см х 300 м | рул. | 264.80 | 5 | 3920109000
Рушник паперовий V-складання, 160 арк. | пач. | 39.60 | 60 | 4818209100
Контейнер алюмінієвий 850 мл | шт. | 7.20 | 400 | 7612908000
Соломинка паперова 6х200 мм, 250 шт. | упак. | 92.10 | 8 | 4823909800
Губка кухонна, 10 шт. | упак. | 48.70 | 15 | 3924100000
Мило рідке «Лаванда», 5 л | кан. | 171.50 | 4 | 3401300000
Папір пергаментний 38 см х 50 м | рул. | 143.20 | 9 | 4806400000
Цукор у стіках 5 г, 1000 шт. | кор. | 498.60 | 3 | 1701991000""",
    "stationery": """Папір А4 «Еко», клас С, 500 арк. | пач. | 158.35 | 60
Зошит шкільний 48 арк., клітинка | шт. | 21.45 | 180
Олівець графітний HB з гумкою | шт. | 6.15 | 240
Клей-олівець 21 г | шт. | 27.80 | 72
Фарби акварельні, 12 кольорів | набір | 68.90 | 45
Пластилін, 10 кольорів | набір | 54.25 | 45
Крейда біла, 100 шт. | кор. | 83.60 | 12
Маркер для дошки, синій | шт. | 32.70 | 50
Губка магнітна для дошки | шт. | 61.10 | 16
Файл А4 прозорий 40 мкм, 100 шт. | упак. | 97.45 | 30
Скріпки 28 мм, 100 шт. | кор. | 14.30 | 40
Ножиці дитячі 13 см | шт. | 39.95 | 60
Лінійка пластикова 30 см | шт. | 11.60 | 90
Папка на гумці А4 | шт. | 43.75 | 64
Картон кольоровий А4, 14 арк. | набір | 36.20 | 80
Щоденник шкільний, тверда обкладинка | шт. | 88.15 | 55
Дошка магнітно-маркерна 120х180 см | шт. | 3264.00 | 2
Глобус політичний 32 см | шт. | 1127.40 | 3
Калькулятор настільний 12-розрядний | шт. | 246.85 | 10
Стікери 76х76 мм, 100 арк. | блок | 19.40 | 75
Коректор-стрічка 5 мм х 8 м | шт. | 41.05 | 35
Діркопробивач на 30 аркушів | шт. | 214.50 | 6""",
    "garden": """Саджанець яблуні «Голден», 2-річний | шт. | 185.00 | 40
Субстрат торф’яний, 70 л | мішок | 214.60 | 25
Добриво мінеральне NPK 16-16-16 | кг | 38.45 | 150
Агроволокно біле 23 г/м², 3,2х100 м | рул. | 1196.00 | 3
Шпагат джутовий 500 г | шт. | 92.30 | 18""",
    "metal": """Арматура А500С d12 | т | 28640.00 | 1.35 | 7214200000
Труба профільна 40х20х2 мм | м | 96.75 | 120 | 7306611000
Лист оцинкований 0,5х1250х2500 | шт. | 948.20 | 16 | 7210490000
Електроди 3 мм, пачка 2,5 кг | пач. | 327.50 | 8 | 8311100000
Круг відрізний 125х1,2 мм | шт. | 24.60 | 75 | 6804229000""",
    "medical": """Рукавички оглядові латексні S, 50 пар | упак. | 212.40 | 20
Термометр електронний | шт. | 148.75 | 12
Серветки спиртові 65х30 мм, 100 шт. | упак. | 46.90 | 35
Тонометр автоматичний на плече | шт. | 1385.00 | 2""",
    "it": """Абонентська підтримка сайту (тариф «Бізнес») | міс. | 4800.00 | 3
Налаштування резервного копіювання | год. | 750.00 | 6.5
Доопрацювання модуля онлайн-запису | год. | 920.00 | 14
Хмарне сховище 500 ГБ | міс. | 389.50 | 3""",
    "freight": """Перевезення вантажу Дніпро — Полтава, авто 5 т | рейс | 9450.00 | 2
Перевезення вантажу Дніпро — Суми, авто 10 т | рейс | 16800.00 | 1
Послуги вантажника | люд.-год | 185.00 | 12
Простій автомобіля під розвантаженням | год | 420.00 | 3.5""",
    "photo": """Предметна фотозйомка, пакет «Каталог» | - | 145.00 | 48
Ретушування фотографій | - | 65.00 | 48
Оренда студії, година | - | 550.00 | 4""",
    "furniture": """Стілець «Вів’єн», каркас бук, тканина сіра | шт. | 2940.00 | 8
Стіл обідній розсувний 120/160х80 | шт. | 9870.00 | 2
Полиця настінна 90 см, дуб сонома | шт. | 618.00 | 5
Тумба приліжкова з двома шухлядами | шт. | 2256.00 | 4""",
    "bakery": """Хліб житній формовий 0,6 кг | шт. | 28.40 | 80
Булочка з маком 80 г | шт. | 14.75 | 120
Борошно пшеничне в/ґ | кг | 19.60 | 75
Дріжджі пресовані | кг | 88.50 | 4.5""",
    "sewing": """Пошиття фартухів за ескізом | шт | 385.00 | 25
Вишивка логотипу до 10 см | шт | 95.00 | 25
Доставка кур’єром | посл. | 180.00 | 1""",
    "auto": """Олива моторна 5W-40, 4 л | шт | 1185.00 | 6
Фільтр масляний | шт | 214.50 | 10
Колодки гальмівні передні, к-т | к-т | 1467.00 | 3
Рідина омивача зимова -20 °С, 5 л | кан | 132.80 | 20""",
}

# key, quality, layout, format, type, goods (with slice), vat, supplier, buyer, number, issued, due, defect
SPECS = [
    ("h01", "digital", "payslip", "pdf", "invoice", "electro:0:8", 20, "soroka", "zavod", "СЕ-004817", (2026, 10, 12), None, None),
    ("h02", "digital", "register", "pdf", "delivery_note", "horeca:0:14", 20, "lyzhka", "hotel", "ЛЖ00-001962", (2026, 11, 3), None, None),
    ("h03", "digital", "longlist", "pdf", "invoice", "stationery:0:22", 20, "ravlyk", "school", "3078", (2026, 8, 17), (2026, 8, 28), None),
    ("h04", "digital", "online", "pdf", "invoice", "it:0:4", 20, "kit", "med", "INV-2026-0713", (2026, 9, 30), (2026, 10, 14), "total"),
    ("h05", "digital", "discount", "pdf", "invoice", "garden:0:5", 20, "kavun", "astro", "КЕ/652", (2026, 10, 21), None, None),
    ("h06", "scan", "release", "pdf", "delivery_note", "metal:0:5", 20, "zavod", "khmara", "1149", (2026, 9, 8), None, None),
    ("h07", "scan", "tariff", "jpg", "invoice", "freight:0:4", 20, "khmara", "lyzhka", "77/26-П", (2026, 12, 2), (2026, 12, 9), "code"),
    ("h08", "scan", "gross", "png", "invoice", "furniture:0:4", 20, "mebli", "hotel", "ТТ-319", (2026, 11, 16), None, None),
    ("h09", "scan", "payment", "jpg", "other", None, None, "ravlyk", "fop2", "508", (2026, 11, 24), None, "other"),
    ("h10", "bad_scan", "payslip", "jpg", "invoice", "electro:2:7", 20, "soroka", "ravlyk", "СЕ-005230", (2026, 11, 19), None, None),
    ("h11", "bad_scan", "solo", "jpg", "invoice", "photo:0:3", 0, "fop1", "mebli", "47", (2026, 12, 7), None, None),
    ("h12", "bad_scan", "release", "jpg", "delivery_note", "auto:0:4", 20, "astro", "khmara", "2206", (2026, 10, 5), None, "line"),
    ("h13", "bad_scan", "form", "jpg", "delivery_note", "bakery:0:3", 20, "lyzhka", "fop3", None, (2026, 9, 23), None, "number"),
    ("h14", "bad_scan", "register", "jpg", "delivery_note", "horeca:4:11", 20, "lyzhka", "school", "ЛЖ00-002045", (2026, 11, 26), None, None),
    ("h15", "bad_scan", "release", "jpg", None, None, None, None, None, None, None, None, "duplicate:h06"),
    ("h16", "bad_scan", "online", "jpg", "invoice", "sewing:0:3", 0, "fop3", "hotel", "INV-2026-0098", (2026, 10, 27), (2026, 11, 6), None),
    ("h17", "bad_scan", "gross", "jpg", "invoice", "medical:0:4", 7, "med", "school", "МП-1684", (2026, 12, 10), None, None),
    ("h18", "bad_scan", "form", "jpg", "delivery_note", "bakery:0:4", 20, "lyzhka", "fop2", "915", (2026, 12, 1), None, None),
]


def make_content(spec: tuple) -> dict:
    key, _, layout, _, doc_type, goods, vat, supplier, buyer, number, issued, due, defect = spec
    s, b = party(supplier), party(buyer)
    issue = date(*issued)
    d = {
        "layout": layout, "s": s, "b": b, "lines": [],
        "doc_type": doc_type, "number": number, "issue_date": issue, "due_date": date(*due) if due else None,
        "supplier_name": s["name"], "supplier_code": s["code"], "supplier_iban": s["iban"],
        "buyer_name": b["name"], "buyer_code": b["code"], "currency": "UAH",
        "items": [], "subtotal": None, "vat_rate": None, "vat_amount": None, "total": None,
    }
    if doc_type == "other":
        d["total"] = D("27436.80")
        return d

    pool, start, stop = goods.split(":")
    for i, row in enumerate(GOODS[pool].splitlines()[int(start):int(stop)]):
        cells = [c.strip() for c in row.split("|")]
        name, unit, price, quantity = cells[:4]
        line = {"name": name, "unit": None if unit == "-" else unit, "price": D(price), "quantity": D(quantity),
                "uktzed": cells[4] if len(cells) > 4 else None, "discount": D("0.00")}
        line["amount"] = half_up(line["price"] * line["quantity"])
        if layout == "discount" and i != 1:
            line["discount"] = half_up(line["amount"] * D("0.05"))
            line["amount"] -= line["discount"]
        d["lines"].append(line)
    if defect == "line":  # two digits swapped by whoever typed it
        assert d["lines"][1]["amount"] == D("2145.00")
        d["lines"][1]["amount"] = D("2415.00")

    summed = sum(x["amount"] for x in d["lines"])
    if layout == "gross":  # prices, line sums and the total are printed with VAT only
        total, subtotal = summed, None
        vat_amount = half_up(total * vat / (100 + vat))
    else:
        subtotal = summed
        vat_amount = half_up(subtotal * vat / 100)
        total = subtotal + vat_amount
    if defect == "total":
        total += D("1000.00")
    d.update(subtotal=subtotal, vat_rate=D(vat), vat_amount=vat_amount, total=total)
    net = layout != "gross"
    d["items"] = [{"name": x["name"], "unit": x["unit"], "quantity": x["quantity"],
                   "unit_price": x["price"] if net else None, "amount": x["amount"] if net else None} for x in d["lines"]]
    if layout == "form":
        d["supplier_iban"] = None  # such forms do not carry an account
        d["currency"] = None  # nor any currency sign: corrected after the measurement, see reports/README.md
    if defect == "code":
        good = d["buyer_code"]
        d["buyer_code"] = next(good[:5] + c + good[6:] for c in "0123456789"
                               if c != good[5] and not valid_edrpou(good[:5] + c + good[6:]))
    return d


# ---------------------------------------------------------------- drawing


class Sheet(Page):
    """Page with colour and free tables."""

    def ink(self, x, y, s, size, rgb, bold=False, align="l"):
        width = self.width(s, size, bold)
        left = x - (width if align == "r" else width / 2 if align == "c" else 0)
        assert left >= 8 and left + width <= self.w - 8, f"text leaves page: {s!r}"
        self.c.setFillColorRGB(*rgb)
        self.c.setFont(self.font(bold), size)
        self.c.drawString(left, self.h - y, s)

    def band(self, x, y, w, h, rgb):
        self.c.setFillColorRGB(*rgb)
        self.c.rect(x, self.h - y - h, w, h, stroke=0, fill=1)

    def row(self, x, y, widths, cells, aligns, size=8.5, bold=False, pad=3.0, border=0.5, fill=None, only_h=False, ink=None):
        wrapped = [self.wrap(str(c), w - 5, size, bold) for c, w in zip(cells, widths, strict=True)]
        for lines, w, c in zip(wrapped, widths, cells):
            assert all(self.width(line, size, bold) <= w - 2 for line in lines), f"cell overflow: {c!r}"
        height = max(map(len, wrapped)) * size * 1.18 + pad * 2
        if fill:
            self.band(x, y, sum(widths), height, fill)
        left = x
        for lines, w, a in zip(wrapped, widths, aligns):
            if border and not only_h:
                self.rect(left, y, w, height, border)
            anchor = left + (3 if a == "l" else w - 3 if a == "r" else w / 2)
            top = y + (height - len(lines) * size * 1.18) / 2 + size * 0.92
            for k, text in enumerate(lines):
                if ink:
                    self.ink(anchor, top + k * size * 1.18, text, size, ink, bold, a)
                else:
                    self.text(anchor, top + k * size * 1.18, text, size, bold, a)
            left += w
        if only_h:
            self.line(x, y + height, x + sum(widths), y + height, border, gray=0.6)
        return y + height

    def mark(self, what: str, x: float, y: float):
        (self.stamp_at if what == "stamp" else self.sign_at).append((self.number, x, y))


def code_word(p: dict) -> str:
    return "РНОКПП" if p["person"] else "ЄДРПОУ"


def layout_payslip(d: dict) -> Sheet:
    """Accounting-software export with a payment sample on top."""
    p, s, b = Sheet("sans"), d["s"], d["b"]
    p.text(297, 34, "Зразок заповнення платіжної інструкції", 9, True, "c")
    p.rect(36, 40, 523, 66)
    p.text(42, 53, "Отримувач", 8.5)
    p.text(98, 53, s["name"], 9, True)
    p.text(42, 68, "Код", 8.5)
    p.rect(98, 58, 90, 14, 0.8)
    p.text(102, 68, d["supplier_code"], 9.5, True)
    p.text(42, 86, "Банк отримувача", 8)
    p.text(42, 99, s["bank"], 9, True)
    p.text(300, 86, "КРЕДИТ рах. №", 8)
    p.rect(296, 89, 258, 14, 0.8)
    p.text(300, 99.5, d["supplier_iban"], 9.5, True)
    p.text(36, 136, f"Рахунок на оплату № {d['number']} від {long_date(d['issue_date'])}", 14, True)
    p.line(36, 143, 559, 143, 1.6)
    y = 160
    p.text(36, y, "Постачальник:", 9)
    p.text(112, y, s["name"], 9.5, True)
    y = p.para(112, y + 12, f"п/р {d['supplier_iban']}, банк {s['bank']}, {s['address']}, тел.: {s['phone']}, "
                            f"код за ЄДРПОУ {d['supplier_code']}, ІПН {s['vat_id']}", 445, 8.5)
    y += 8
    p.text(36, y, "Покупець:", 9)
    p.text(112, y, b["name"], 9.5, True)
    y = p.para(112, y + 12, f"{b['address']}, код за ЄДРПОУ {d['buyer_code']}, тел.: {b['phone']}", 445, 8.5)
    y += 4
    p.text(36, y, "Договір:", 9)
    p.text(112, y, "№ 18/03-П від 18.03.2026", 9)
    y += 10
    w, a = (22, 52, 208, 58, 38, 68, 77), "cllrlrr"
    y = p.row(36, y, w, ("№", "Артикул", "Товар", "Кількість", "", "Ціна без ПДВ", "Сума без ПДВ"), "ccccccc", 8.5, True, 4, fill=(0.93, 0.92, 0.86))
    for i, x in enumerate(d["lines"], 1):
        y = p.row(36, y, w, (i, f"{x['uktzed'][:4]}-{i * 7 + 11:03d}", x["name"], plain_qty(x["quantity"]), x["unit"],
                             grouped(x["price"]), grouped(x["amount"])), a)
    y += 16
    for label, v in (("Разом:", d["subtotal"]), ("Сума ПДВ:", d["vat_amount"]), ("Усього з ПДВ:", d["total"])):
        p.text(478, y, label, 9.5, True, "r")
        p.text(556, y, grouped(v), 9.5, True, "r")
        y += 14
    p.text(36, y + 4, f"Всього найменувань {len(d['lines'])}, на суму {grouped(d['total'])} грн.", 9)
    y = p.para(36, y + 17, in_words(d["total"]), 520, 9.5, True)
    y = p.para(36, y, f"У т.ч. ПДВ 20%: {in_words(d['vat_amount'])}", 520, 9.5, True)
    p.line(36, y, 559, y, 1.6)
    p.text(300, y + 30, "Виписав(ла): ______________________ Сорока І. П.", 9)
    p.mark("sign", 370, y + 26)
    p.mark("stamp", 470, y - 28)
    return p


def layout_register(d: dict) -> Sheet:
    """Dense landscape delivery note: every value with and without VAT."""
    p, s, b = Sheet("narrow", (842.0, 595.0)), d["s"], d["b"]
    p.text(30, 30, f"Постачальник  {s['name']}, код ЄДРПОУ {d['supplier_code']}, ІПН {s['vat_id']}", 9.5)
    p.text(30, 42, f"Адреса  {s['address']}, тел. {s['phone']}", 9.5)
    p.text(30, 54, f"Р/р  {spaced(d['supplier_iban'])} в {s['bank']}", 9.5)
    p.text(30, 69, f"Одержувач  {b['name']}, код ЄДРПОУ {d['buyer_code']}", 9.5)
    p.text(30, 81, f"Адреса доставки  {b['address']}", 9.5)
    p.text(812, 30, "Умова продажу: безготівковий розрахунок", 9, align="r")
    p.text(812, 42, "Замовлення № З-7741 від 30.10.2026", 9, align="r")
    p.text(421, 104, f"ВИДАТКОВА НАКЛАДНА № {d['number']}", 14, True, "c")
    p.text(421, 118, f"від {long_date(d['issue_date'])}", 11, align="c")
    w = (24, 66, 236, 38, 46, 60, 60, 80, 74, 98)
    y = p.row(30, 128, w, ("№ з/п", "Код УКТЗЕД", "Найменування товару", "Од. вим.", "К-сть", "Ціна без ПДВ, грн", "Ціна з ПДВ, грн",
                           "Сума без ПДВ, грн", "ПДВ 20%, грн", "Сума з ПДВ, грн"), "c" * 10, 8.8, True, 2.5)
    y = p.row(30, y, w, range(1, 11), "c" * 10, 7, pad=1)
    for i, x in enumerate(d["lines"], 1):
        tax = x["amount"] / 5
        assert tax == half_up(tax) and x["price"] * D("1.2") == half_up(x["price"] * D("1.2"))
        y = p.row(30, y, w, (i, x["uktzed"], x["name"], x["unit"], plain_qty(x["quantity"]), grouped(x["price"]), grouped(x["price"] * D("1.2")),
                             grouped(x["amount"]), grouped(tax), grouped(x["amount"] + tax)), "cclcrrrrrr", 9.2, pad=2.4)
    y = p.row(30, y, (530, 80, 74, 98), ("Разом", grouped(d["subtotal"]), grouped(d["vat_amount"]), grouped(d["total"])), "rrrr", 9.6, True, 3)
    y = p.para(30, y + 18, f"Всього відпущено на суму {grouped(d['total'])} грн з ПДВ ({in_words(d['total'])})", 780, 10)
    p.text(30, y + 26, "Відпустив  ________________________  комірник Ложкіна Т. А.", 10)
    p.text(470, y + 26, "Отримав  ________________________  за довіреністю № ____", 10)
    p.mark("sign", 90, y + 22)
    p.mark("stamp", 200, y + 24)
    return p


def layout_longlist(d: dict) -> Sheet:
    """Two pages with a page subtotal in between."""
    p, s, b = Sheet("micro"), d["s"], d["b"]
    p.text(40, 44, s["name"], 13, True)
    p.para(40, 58, f"{s['address']}. Тел. {s['phone']}", 300, 8.5, gray=0.25)
    p.text(555, 44, "РАХУНОК", 18, True, "r")
    p.text(555, 60, f"№ {d['number']}", 12, align="r")
    p.text(555, 74, dotted(d["issue_date"]), 11, align="r")
    p.line(40, 86, 555, 86, 1.2)
    y = 102
    for label, value in (("Реквізити для оплати", d["supplier_iban"]), ("Банк", s["bank"]), ("ЄДРПОУ продавця", d["supplier_code"]),
                         ("Платник", b["name"]), ("ЄДРПОУ платника", d["buyer_code"]), ("Адреса платника", b["address"]),
                         ("Сплатити до", dotted(d["due_date"]))):
        p.text(40, y, label, 9, gray=0.35)
        p.text(160, y, value, 9.5)
        y += 14.5
    w, a = (24, 236, 50, 48, 72, 85), "clcrrr"
    head = ("№", "Найменування", "Од. виміру", "Кіл-ть", "Ціна, грн", "Сума, грн")

    def header(top):
        return p.row(40, top, w, head, "cccccc", 9, True, 4, fill=(0.88, 0.9, 0.94))

    y = header(y + 6)
    split = 15
    for i, x in enumerate(d["lines"], 1):
        if i == split + 1:
            part = sum(v["amount"] for v in d["lines"][:split])
            p.row(40, y, (430, 85), ("Разом по аркушу 1", grouped(part)), "rr", 9, pad=4)
            p.text(555, 815, f"Рахунок № {d['number']} від {dotted(d['issue_date'])}, аркуш 1 з 2", 8, align="r", gray=0.3)
            p.new_page()
            y = p.row(40, header(50), (430, 85), ("Перенесено з аркуша 1", grouped(part)), "rr", 9, pad=4)
        y = p.row(40, y, w, (i, x["name"], x["unit"], plain_qty(x["quantity"]), grouped(x["price"]), grouped(x["amount"])), a, 9.2, pad=6)
    for label, v in (("Усього без ПДВ", d["subtotal"]), ("ПДВ 20%", d["vat_amount"]), ("Усього до оплати з ПДВ", d["total"])):
        y = p.row(40, y, (430, 85), (label, grouped(v)), "rr", 9.5, True, 4)
    y = p.para(40, y + 22, f"До оплати: {in_words(d['total'])}.", 510, 10)
    p.text(40, y + 12, "Ціни вказані без урахування ПДВ. Самовивіз зі складу за наявності довіреності.", 8.5, gray=0.25)
    p.text(40, y + 50, "Менеджер _________________ Равлюк О. С.", 10)
    p.text(555, 815, f"Рахунок № {d['number']} від {dotted(d['issue_date'])}, аркуш 2 з 2", 8, align="r", gray=0.3)
    return p


def layout_online(d: dict) -> Sheet:
    """Template of an online billing service."""
    p, s, b = Sheet("sans"), d["s"], d["b"]
    teal, soft = (0.05, 0.38, 0.42), (0.9, 0.95, 0.95)
    p.band(0, 0, 595, 74, teal)
    p.ink(40, 34, "Рахунок до сплати", 19, (1, 1, 1), True)
    p.ink(40, 54, d["number"], 12, (1, 1, 1))
    p.ink(555, 30, "До сплати", 9, (1, 1, 1), align="r")
    p.ink(555, 54, f"{grouped(d['total'])} ₴", 18, (1, 1, 1), True, "r")
    for x, label, value in ((40, "Дата виставлення", dotted(d["issue_date"])), (200, "Оплатити до", dotted(d["due_date"])), (360, "Валюта", "гривня (UAH)")):
        p.ink(x, 98, label, 8.5, (0.4, 0.4, 0.4))
        p.text(x, 113, value, 11, True)
    bottoms = []
    for x, label, q, name, code, extra in (
        (40, "ВІД КОГО", s, d["supplier_name"], d["supplier_code"], f"IBAN: {spaced(d['supplier_iban'])}"),
        (310, "КОМУ", b, d["buyer_name"], d["buyer_code"], None),
    ):
        p.ink(x, 146, label, 8.5, teal, True)
        y = p.para(x, 162, name, 240, 11, True)
        y = p.para(x, y, f"{code_word(q)}: {code}", 240, 9.5)
        y = p.para(x, y, q["address"], 240, 9.5)
        if extra:
            y = p.para(x, y, extra, 245, 9.5)
            y = p.para(x, y, q["bank"], 240, 9.5)
        bottoms.append(y)
    y = max(bottoms) + 12
    w, a = (255, 90, 80, 90), "lrrr"
    y = p.row(40, y, w, ("Опис", "Ціна", "Кількість", "Разом"), a, 9.5, True, 6, 0, teal, ink=(1, 1, 1))
    for x in d["lines"]:
        y = p.row(40, y, w, (x["name"], f"{grouped(x['price'])} ₴", f"{plain_qty(x['quantity'])} {x['unit']}", f"{grouped(x['amount'])} ₴"),
                  a, 9.8, pad=7, only_h=True)
    y += 24
    tax = "Без ПДВ" if d["vat_rate"] == 0 else "ПДВ (20%)"
    for label, v in (("Проміжний підсумок", d["subtotal"]), (tax, d["vat_amount"])):
        p.text(435, y, label, 10, align="r")
        p.text(552, y, f"{grouped(v)} ₴", 10, align="r")
        y += 17
    p.band(300, y - 8, 255, 26, soft)
    p.text(435, y + 9, "Разом до сплати", 11, True, "r")
    p.text(552, y + 9, f"{grouped(d['total'])} ₴", 11, True, "r")
    y += 52
    rng = random.Random(f"{SEED}:qr:{d['number']}")  # decoration, not a real code
    for r in range(21):
        for c in range(21):
            corner = [max(abs(r - cy), abs(c - cx)) for cy, cx in ((3, 3), (3, 17), (17, 3))]
            if min(corner) <= 4:
                on = min(corner) in (0, 1, 3)
            else:
                on = rng.random() < 0.48
            if on:
                p.band(40 + c * 3.4, y + r * 3.4, 3.45, 3.45, (0, 0, 0))
    p.text(125, y + 16, "Призначення платежу:", 9, True)
    p.para(125, y + 30, f"Оплата згідно з рахунком {d['number']} від {dotted(d['issue_date'])}"
           + (", без ПДВ." if d["vat_rate"] == 0 else ", у т. ч. ПДВ."), 300, 9)
    p.para(40, y + 104, "Рахунок сформовано автоматично та є дійсним без підпису й печатки.", 500, 8.5, gray=0.4)
    p.mark("stamp", 470, y + 50)
    p.mark("sign", 440, y + 60)
    return p


def layout_discount(d: dict) -> Sheet:
    """Line discount in hryvnias between the price and the sum."""
    p, s, b = Sheet("treb"), d["s"], d["b"]
    p.text(297, 48, f"РАХУНОК-ФАКТУРА № {d['number']}", 14, True, "c")
    p.text(297, 65, quoted_date(d["issue_date"]), 10.5, align="c")
    y = 84
    for title, q, code in (("Платник", b, d["buyer_code"]), ("Продавець", s, d["supplier_code"])):
        top = y
        p.text(44, y + 14, title, 9, True)
        yy = p.para(120, y + 14, q["name"], 430, 10, True)
        yy = p.para(120, yy, f"ідент. код {code}; {q['address']}", 430, 9)
        if q is s:
            yy = p.para(120, yy, f"рахунок {d['supplier_iban']}, {s['bank']}", 430, 9)
        p.rect(38, top, 519, yy - top, 0.6)
        y = yy + 6
    p.text(38, y + 12, "Підстава: замовлення покупця № 91 від 19.10.2026. Оплата протягом 3 банківських днів.", 9)
    w, a = (24, 185, 50, 45, 68, 65, 82), "clrcrrr"
    y = p.row(38, y + 22, w, ("№", "Товар", "К-ть", "Од.", "Ціна без ПДВ", "Знижка, грн", "Сума зі знижкою без ПДВ"), "ccccccc", 8.8, True, 4)
    for i, x in enumerate(d["lines"], 1):
        y = p.row(38, y, w, (i, x["name"], plain_qty(x["quantity"]), x["unit"], grouped(x["price"]),
                             grouped(x["discount"]) if x["discount"] else "—", grouped(x["amount"])), a, 9, pad=4)
    y += 18
    p.text(38, y, f"Надано знижку на суму {grouped(sum(x['discount'] for x in d['lines']))} грн", 9)
    for label, v in (("Разом без ПДВ", d["subtotal"]), ("ПДВ 20 %", d["vat_amount"]), ("Разом з ПДВ", d["total"])):
        p.text(465, y, label, 10, align="r")
        p.text(554, y, grouped(v), 10, label.endswith("з ПДВ"), "r")
        y += 16
    y = p.para(38, y + 8, f"Сума до сплати: {in_words(d['total'])}", 515, 10)
    p.text(38, y + 34, "Директор ____________________ Смугастий Р. В.", 10)
    return p


def layout_release(d: dict) -> Sheet:
    """Accounting-software delivery note signed by both sides."""
    p, s, b = Sheet("sans"), d["s"], d["b"]
    p.text(40, 48, f"Видаткова накладна № {d['number']} від {long_date(d['issue_date'])}", 14, True)
    p.line(40, 55, 555, 55, 1.8)
    y = 74
    p.text(40, y, "Постачальник:", 9.5)
    y = p.para(120, y, s["name"], 430, 10, True)
    y = p.para(120, y, f"р/р {d['supplier_iban']} у банку {s['bank']}, {s['address']}, тел.: {s['phone']}, "
                       f"код за ЄДРПОУ {d['supplier_code']}, ІПН {s['vat_id']}", 430, 9) + 7
    p.text(40, y, "Покупець:", 9.5)
    y = p.para(120, y, b["name"], 430, 10, True)
    y = p.para(120, y, f"р/р {b['iban']}, {b['address']}, код за ЄДРПОУ {d['buyer_code']}", 430, 9) + 7
    p.text(40, y, "Договір:", 9.5)
    p.text(120, y, f"Договір поставки № {int(d['supplier_code'][4:7]) % 90 + 10}-26 від 02.02.2026", 9.5)
    p.text(40, y + 15, "Склад:", 9.5)
    p.text(120, y + 15, "Основний", 9.5)
    y += 24
    coded = all(x["uktzed"] for x in d["lines"])
    if coded:
        w, a = (22, 64, 182, 52, 38, 72, 85), "cclrcrr"
        head = ("№", "Код УКТЗЕД", "Товар", "Кіл-сть", "Од.", "Ціна без ПДВ", "Сума без ПДВ")
    else:
        w, a, head = (22, 246, 52, 38, 72, 85), "clrcrr", ("№", "Товар", "Кіл-сть", "Од.", "Ціна без ПДВ", "Сума без ПДВ")
    y = p.row(40, y, w, head, "c" * len(w), 9, True, 4, 0.8, (0.92, 0.92, 0.92))
    for i, x in enumerate(d["lines"], 1):
        cells = [i, x["uktzed"], x["name"], plain_qty(x["quantity"], 3), x["unit"], grouped(x["price"]), grouped(x["amount"])]
        y = p.row(40, y, w, cells if coded else cells[:1] + cells[2:], a, 9.2, pad=4)
    y += 17
    for label, v in (("Разом:", d["subtotal"]), ("Сума ПДВ:", d["vat_amount"]), ("Всього з ПДВ:", d["total"])):
        p.text(462, y, label, 10, True, "r")
        p.text(552, y, grouped(v), 10, True, "r")
        y += 15
    p.text(40, y + 3, f"Всього найменувань {len(d['lines'])}, на суму {grouped(d['total'])} грн", 9.5)
    y = p.para(40, y + 17, f"{in_words(d['total'])}, у т.ч. ПДВ 20%", 510, 9.5, True)
    p.line(40, y, 555, y, 1.8)
    p.text(40, y + 20, "Від постачальника*", 9.5, True)
    p.text(310, y + 20, "Отримав(ла)", 9.5, True)
    p.text(40, y + 52, "Відвантажив ______________________", 9.5)
    p.text(310, y + 52, "Отримав ______________________", 9.5)
    p.text(310, y + 68, "За довіреністю № 118 від 01.09.2026", 9)
    p.text(40, y + 84, "* Відповідальний за здійснення господарської операції та правильність її оформлення", 7.5)
    p.mark("sign", 110, y + 46)
    p.mark("sign", 365, y + 46)
    p.mark("stamp", 190, y + 26)
    return p


def layout_tariff(d: dict) -> Sheet:
    """Invoice for services with a period and a tariff."""
    p, s, b = Sheet("verd"), d["s"], d["b"]
    p.text(555, 40, "Додаток до договору перевезення № Т-15 від 11.05.2026", 8, align="r", gray=0.2)
    p.text(297, 70, f"РАХУНОК № {d['number']}", 14, True, "c")
    p.text(297, 86, "за надані транспортні послуги", 10, align="c")
    p.text(40, 108, "м. Дніпро", 9.5)
    p.text(555, 108, long_date(d["issue_date"], " року"), 9.5, align="r")
    w = (257, 258)
    left = [("Виконавець", True), (s["name"], True), (f"Код ЄДРПОУ {d['supplier_code']}", False), (s["address"], False), ("IBAN", False),
            (d["supplier_iban"], False), (s["bank"], False), (f"ІПН {s['vat_id']}", False)]
    right = [("Замовник", True), (b["name"], True), (f"Код ЄДРПОУ {d['buyer_code']}", False), (b["address"], False), (f"Тел. {b['phone']}", False)]
    ends = []
    for x, rows in ((46, left), (303, right)):
        y = 134
        for text, bold in rows:
            y = p.para(x, y, text, 245, 9, bold)
        ends.append(y)
    p.rect(40, 118, w[0], max(ends) - 118)
    p.rect(297, 118, w[1], max(ends) - 118)
    y = max(ends) + 12
    w, a = (190, 88, 57, 50, 60, 70), "lccrrr"
    y = p.row(40, y, w, ("Вид послуги", "Період надання", "Одиниця", "Обсяг", "Тариф, грн", "Вартість, грн"), "cccccc", 8.2, True, 5)
    for i, x in enumerate(d["lines"]):
        period = ("03.11–21.11.2026", "17.11.2026", "03.11–21.11.2026", "17.11.2026")[i]
        y = p.row(40, y, w, (x["name"], period, x["unit"], plain_qty(x["quantity"]), grouped(x["price"], " ", "."), grouped(x["amount"], " ", ".")), a, 8.5, pad=5)
    for label, v in (("Вартість послуг без ПДВ", d["subtotal"]), ("ПДВ, 20%", d["vat_amount"]), ("Загальна вартість з ПДВ", d["total"])):
        y = p.row(40, y, (445, 70), (label, grouped(v, " ", ".")), "rr", 8.5, True, 5)
    y = p.para(40, y + 22, f"Загальна вартість послуг: {in_words(d['total'])}.", 510, 9.5)
    p.text(40, y + 8, f"Рахунок підлягає оплаті не пізніше {long_date(d['due_date'], ' року')}.", 9.5, True)
    p.text(40, y + 50, "Виконавець ____________________", 9.5)
    p.text(320, y + 50, "М. П.", 9.5)
    p.mark("sign", 125, y + 44)
    p.mark("stamp", 340, y + 44)
    return p


def layout_gross(d: dict) -> Sheet:
    """Shop invoice: prices, sums and the total are printed with VAT only."""
    p, s, b = Sheet("treb"), d["s"], d["b"]
    rate = int(d["vat_rate"])
    p.text(40, 50, s["name"], 15, True)
    p.text(40, 66, f"{s['address']}  |  {s['phone']}", 9)
    p.text(40, 80, f"ЄДРПОУ {d['supplier_code']}  |  {d['supplier_iban']}", 9)
    p.text(40, 94, s["bank"], 9)
    p.rect(40, 106, 515, 30, 1.2)
    p.text(50, 126, "Рахунок покупцеві", 13, True)
    p.text(330, 126, f"№ {d['number']}", 12, True)
    p.text(545, 126, f"від {dotted(d['issue_date'])}", 11, align="r")
    p.text(40, 158, "Кому:", 10)
    p.text(80, 158, b["name"], 10.5, True)
    p.text(80, 173, f"ЄДРПОУ {d['buyer_code']}, {b['address']}", 9.5)
    w, a = (28, 82, 78, 46, 50, 231), "crrrcl"
    y = p.row(40, 190, w, ("№", "Сума з ПДВ, грн", "Ціна з ПДВ, грн", "Кільк.", "Одиниця", "Назва товару"), "cccccc", 9, True, 5)
    for i, x in enumerate(d["lines"], 1):
        y = p.row(40, y, w, (i, grouped(x["amount"]), grouped(x["price"]), plain_qty(x["quantity"]), x["unit"], x["name"]), a, 9.8, pad=6)
    y += 24
    p.text(40, y, "Всього до сплати з ПДВ:", 11.5, True)
    p.text(250, y, f"{grouped(d['total'])} грн", 13, True)
    p.text(40, y + 18, f"у тому числі ПДВ {rate}%:", 10)
    p.text(250, y + 18, f"{grouped(d['vat_amount'])} грн", 10)
    y = p.para(40, y + 42, in_words(d["total"]), 510, 10)
    p.text(40, y + 8, "Товар відпускається після надходження коштів. Рахунок дійсний 5 робочих днів.", 9)
    p.text(40, y + 48, "Керівник ____________________", 10)
    p.mark("sign", 105, y + 42)
    p.mark("stamp", 250, y + 14)
    return p


def layout_solo(d: dict) -> Sheet:
    """Sole trader, simplified tax, no VAT, no units."""
    p, s, b = Sheet("serif"), d["s"], d["b"]
    y = 56
    for text, bold in ((s["name"], True), (f"РНОКПП {d['supplier_code']}", False), (s["address"], False), (f"IBAN {d['supplier_iban']}", False),
                       (s["bank"], False), (f"тел. {s['phone']}", False), ("платник єдиного податку, 3 група, не є платником ПДВ", False)):
        p.text(555, y, text, 11.5, bold, "r")
        y += 15
    p.text(297, y + 26, f"Рахунок № {d['number']}", 18, True, "c")
    p.text(297, y + 44, f"від {quoted_date(d['issue_date'])}", 12, align="c")
    y += 74
    y = p.para(50, y, f"Замовник: {b['name']} (код ЄДРПОУ {d['buyer_code']}), {b['address']}", 505, 12)
    w, a = (30, 255, 65, 75, 80), "clcrr"
    y = p.row(50, y + 8, w, ("№", "Найменування робіт, послуг", "Кількість", "Ціна", "Сума"), "ccccc", 11.5, True, 5)
    for i, x in enumerate(d["lines"], 1):
        y = p.row(50, y, w, (i, x["name"], plain_qty(x["quantity"]), grouped(x["price"], ""), grouped(x["amount"], "")), a, 11.5, pad=6)
    y = p.row(50, y, (425, 80), ("Разом без ПДВ", grouped(d["subtotal"], "")), "rr", 11.5, True, 5)
    y = p.para(50, y + 24, f"Усього до сплати {grouped(d['total'], '')} грн ({in_words(d['total'])}), без ПДВ.", 505, 12)
    p.text(50, y + 40, "Підприємець ______________________ О. Д. Хмароплет", 12)
    p.mark("sign", 135, y + 34)
    return p


def layout_form(d: dict) -> Sheet:
    """Half-sheet printed form filled in by hand."""
    p = Sheet("serif", (595.0, 440.0))
    pen = (0.1, 0.16, 0.5)

    def hand(x, y, text, size=12.5, align="l"):
        p.family = "hand"
        p.ink(x, y, text, size, pen, align=align)
        p.family = "serif"

    def blank(x, y, label, value, end, start=None):
        p.text(x, y, label, 11)
        start = start or x + p.width(label, 11) + 5
        p.line(start, y + 3, end, y + 3, 0.5)
        if value:
            hand(start + 6, y, value)

    p.text(210, 40, "НАКЛАДНА №", 15, True)
    p.line(312, 43, 400, 43, 0.6)
    if d["number"]:
        hand(322, 40, d["number"], 15)
    issue = d["issue_date"]
    p.text(200, 62, "«", 11)
    hand(208, 62, f"{issue.day:02d}")
    p.text(228, 62, "»", 11)
    p.line(238, 65, 330, 65, 0.5)
    hand(246, 62, MONTHS[issue.month - 1])
    p.text(336, 62, "20", 11)
    hand(348, 62, f"{issue.year % 100}")
    p.text(368, 62, "р.", 11)
    blank(36, 88, "Від кого", d["supplier_name"], 380)
    blank(390, 88, "код", d["supplier_code"], 559)
    blank(36, 110, "Кому", d["buyer_name"], 400)
    blank(405, 110, "код", d["buyer_code"], 559)
    blank(36, 132, "Через кого", "Мельничук П.", 280)
    blank(300, 132, "Довіреність", "б/н", 559)
    w = (26, 215, 55, 65, 77, 85)
    y = p.row(36, 146, w, ("№", "Найменування", "Од. вим.", "Кількість", "Ціна без ПДВ", "Сума без ПДВ"), "cccccc", 10, True, 3)
    for i in range(5):
        x = d["lines"][i] if i < len(d["lines"]) else None
        left = 36
        cells = (str(i + 1), x["name"], x["unit"], plain_qty(x["quantity"]), grouped(x["price"], "", "-").replace("-", ","), grouped(x["amount"], "")) if x else ("",) * 6
        for cell, width, align in zip(cells, w, "clcrrr"):
            p.rect(left, y, width, 24, 0.5)
            if cell:
                hand(left + (5 if align == "l" else width - 5 if align == "r" else width / 2), y + 17, cell, 12, align)
            left += width
        y += 24
    for label, v in (("Разом", d["subtotal"]), ("ПДВ 20%", d["vat_amount"]), ("Всього з ПДВ", d["total"])):
        p.text(468, y + 15, label, 11, True, "r")
        p.rect(474, y, 85, 20, 0.5)
        hand(554, y + 15, grouped(v, ""), 12, "r")
        y += 20
    p.text(36, y + 26, "Здав ______________________", 11)
    p.text(320, y + 26, "Прийняв ______________________", 11)
    p.mark("sign", 80, y + 20)
    p.mark("sign", 385, y + 20)
    p.mark("stamp", 190, y - 14)
    return p


def layout_payment(d: dict) -> Sheet:
    """Not an invoice: a payment instruction."""
    p, s, b = Sheet("sans"), d["s"], d["b"]
    p.text(297, 60, f"ПЛАТІЖНА ІНСТРУКЦІЯ № {d['number']}", 13, True, "c")
    p.text(297, 78, f"від {dotted(d['issue_date'])}", 11, align="c")
    p.text(555, 60, "Проведено банком", 8, align="r")
    p.rect(40, 96, 515, 280)
    y = 118
    for label, value in (("Платник", d["buyer_name"]), ("Код платника", d["buyer_code"]), ("Рахунок платника", b["iban"]), ("Надавач послуг платника", b["bank"]),
                         ("Сума", f"{grouped(d['total'])} грн"), ("Сума словами", in_words(d["total"])), ("Отримувач", d["supplier_name"]),
                         ("Код отримувача", d["supplier_code"]), ("Рахунок отримувача", d["supplier_iban"]), ("Надавач послуг отримувача", s["bank"]),
                         ("Призначення платежу", "Оплата за канцелярські товари згідно з договором № 61 від 04.06.2026")):
        p.text(50, y, label, 9.5, gray=0.2)
        y = max(p.para(195, y, value, 350, 10, label == "Сума"), y + 13.5) + 8
    p.text(40, 410, "Підпис платника ____________________", 10)
    p.text(320, 410, "Дата виконання 24.11.2026", 10)
    p.mark("sign", 130, 404)
    return p


LAYOUTS = {k: globals()[f"layout_{k}"] for k in
           ("payslip", "register", "longlist", "online", "discount", "release", "tariff", "gross", "solo", "form", "payment")}

# ---------------------------------------------------------------- paper: stamp, signature, scanner, phone


def stamp(img: Image.Image, x: float, y: float, dpi: float, who: dict, rng: random.Random) -> Image.Image:
    r = int(dpi * 0.56)
    size = 2 * r + 8
    layer = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(layer)
    ink, c = (92, 104, 196), size // 2
    for radius, width in ((r, dpi / 40), (r * 0.93, dpi / 110), (r * 0.62, dpi / 90)):
        d.ellipse([c - radius, c - radius, c + radius, c + radius], outline=ink, width=max(1, round(width)))
    font = ImageFont.truetype(str(font_path("Arial Bold.ttf")), max(8, int(r * 0.17)))
    ring = f"{who['short'].upper()} * УКРАЇНА * "
    ring = (ring * 2) if len(ring) < 26 else ring
    for i, ch in enumerate(ring):
        angle = 2 * math.pi * i / len(ring)
        glyph = Image.new("L", (font.size * 2, font.size * 2), 0)
        ImageDraw.Draw(glyph).text((font.size, font.size), ch, font=font, fill=255, anchor="mm")
        glyph = glyph.rotate(-math.degrees(angle), resample=Image.BICUBIC)
        layer.paste(ink, (int(c + math.sin(angle) * r * 0.77 - font.size), int(c - math.cos(angle) * r * 0.77 - font.size)), glyph)
    small = ImageFont.truetype(str(font_path("Arial.ttf")), max(8, int(r * 0.17)))
    d.text((c, c), f"код\n{who['code']}", font=small, fill=ink, anchor="mm", align="center")
    layer = layer.rotate(rng.uniform(-35, 35), resample=Image.BICUBIC, fillcolor="white")
    full = Image.new("RGB", img.size, "white")
    full.paste(layer, (int(x - c), int(y - c)))
    return ImageChops.multiply(img, full)


def signature(img: Image.Image, x: float, y: float, k: float, rng: random.Random) -> Image.Image:
    full = Image.new("RGB", img.size, "white")
    t = np.linspace(0, 1, 260)
    loops, height = rng.uniform(4, 7), rng.uniform(9, 14)
    phase = rng.uniform(0, 6)
    xs = x + (t * 78 + 9 * np.sin(2 * math.pi * loops * t + phase)) * k
    ys = y + (height * np.cos(2 * math.pi * loops * t) * (1 - 0.75 * t) - 5 * t) * k
    ImageDraw.Draw(full).line(list(zip(xs.tolist(), ys.tolist())), fill=(38, 46, 138), width=max(2, round(1.2 * k)), joint="curve")
    return ImageChops.multiply(img, full)


def printed_pages(pdf: bytes, page: Sheet, who: dict, dpi: float, key: str, marks: str) -> list[Image.Image]:
    rng = random.Random(f"{SEED}:marks:{key}")
    pages, k = [], dpi / 72
    document = pdfium.PdfDocument(pdf)
    for number in range(len(document)):
        img = document[number].render(scale=k).to_pil().convert("RGB")
        if "stamp" in marks:
            for n, x, y in page.stamp_at:
                if n == number:
                    img = stamp(img, x * k, y * k, dpi, who, rng)
        if "sign" in marks:
            for n, x, y in page.sign_at:
                if n == number:
                    img = signature(img, x * k, y * k, k, rng)
        pages.append(img)
    return pages


SCANS = {
    "h06": dict(dpi=170, angle=0.6, noise=4, quality=82, marks="stamp sign"),
    "h07": dict(dpi=165, angle=-0.8, noise=4, quality=80, marks="stamp sign"),
    "h08": dict(dpi=160, angle=0.4, noise=3, quality=90, marks="stamp sign", gray=True),
    "h09": dict(dpi=165, angle=-0.5, noise=5, quality=78, marks="sign"),
}


def flatbed(img: Image.Image, key: str, q: dict) -> Image.Image:
    rng = np.random.default_rng(random.Random(f"{SEED}:scan:{key}").randrange(2**32))
    img = img.rotate(q["angle"], resample=Image.BICUBIC, fillcolor=(250, 250, 250)).filter(ImageFilter.GaussianBlur(0.45))
    a = 249 - (255 - np.asarray(img).astype(np.float32)) * 0.93
    a[:, :6] *= np.linspace(0.6, 1, 6)[None, :, None]  # lid shadow along one edge
    a += rng.normal(0, q["noise"], a.shape[:2])[..., None]
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return out.convert("L") if q.get("gray") else out


# corners: page corners inside the frame as fractions (top-left, top-right, bottom-right, bottom-left)
PHOTOS = {
    "h10": dict(size=(1500, 2000), corners=((.09, .06), (.93, .035), (.965, .95), (.045, .93)), table="wood", blur=0.9, motion=(3, 25),
                shade=0.42, light=(0.15, 0.1), hand=(1.0, 0.75, 0.5), creases=("h.5",), noise=8, quality=48, warm=1.06, marks="stamp sign"),
    "h11": dict(size=(1380, 1840), corners=((.13, .045), (.90, .10), (.955, .94), (.05, .90)), table="cloth", blur=0.85, motion=(2, 80),
                shade=0.5, light=(0.9, 0.2), hand=(0.1, 0.95, 0.55), creases=("h.33", "h.66"), noise=10, quality=40, warm=1.1, marks="sign"),
    "h12": dict(size=(1536, 2048), corners=((.05, .09), (.95, .05), (.91, .945), (.10, .965)), table="grey", blur=1.0, motion=(3, 140),
                shade=0.38, light=(0.2, 0.9), hand=(0.95, 0.15, 0.45), creases=("h.5", "v.5"), noise=9, quality=42, warm=0.95, marks="stamp sign"),
    "h13": dict(size=(1600, 1200), corners=((.07, .10), (.92, .05), (.96, .93), (.04, .95)), table="wood", blur=1.1, motion=(2, 10),
                shade=0.45, light=(0.8, 0.1), hand=(0.05, 0.9, 0.5), creases=("v.5",), noise=10, quality=38, warm=1.12, marks="stamp sign"),
    "h14": dict(size=(2048, 1536), corners=((.045, .10), (.95, .055), (.97, .925), (.03, .95)), table="grey", blur=0.8, motion=(2, 40),
                shade=0.35, light=(0.3, 0.2), hand=(0.9, 1.0, 0.5), creases=("v.5",), noise=7, quality=50, warm=1.03, marks="stamp sign", exif=True),
    "h15": dict(size=(1536, 2048), corners=((.10, .05), (.92, .075), (.96, .93), (.04, .955)), table="cloth", blur=1.0, motion=(3, 60),
                shade=0.45, light=(0.1, 0.5), hand=(1.0, 0.9, 0.5), creases=("h.5",), noise=9, quality=42, warm=1.08, marks="stamp sign"),
    "h16": dict(size=(1380, 1840), corners=((.06, .06), (.91, .04), (.96, .96), (.09, .93)), table="wood", blur=0.75, motion=(2, 120),
                shade=0.4, light=(0.85, 0.85), hand=(0.0, 0.1, 0.5), creases=("h.33", "h.66"), noise=9, quality=42, warm=0.93, marks="sign"),
    "h17": dict(size=(1380, 1840), corners=((.10, .08), (.96, .05), (.90, .94), (.05, .96)), table="cloth", blur=0.85, motion=(3, 5),
                shade=0.42, light=(0.5, 0.05), hand=(0.1, 1.0, 0.6), creases=("h.5", "v.5"), noise=11, quality=38, warm=1.05, marks="stamp sign"),
    "h18": dict(size=(1600, 1200), corners=((.05, .06), (.95, .10), (.92, .95), (.08, .92)), table="grey", blur=1.1, motion=(3, 100),
                shade=0.4, light=(0.15, 0.85), hand=(0.95, 0.05, 0.45), creases=("v.33", "v.66"), noise=10, quality=40, warm=1.1, marks="stamp sign"),
}


def smooth_noise(rng, height, width, cell, amount):
    small = rng.normal(0, 1, (height // cell + 2, width // cell + 2)).astype(np.float32)
    small = (small - small.min()) / (small.max() - small.min())
    img = Image.fromarray((small * 255).astype(np.uint8)).resize((width, height), Image.BICUBIC)
    return (np.asarray(img).astype(np.float32) / 255 - 0.5) * amount


def tabletop(kind: str, height: int, width: int, rng) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    if kind == "wood":
        warp = smooth_noise(rng, height, width, 260, 60)
        grain = 13 * np.sin((yy + warp) / 9) + 9 * np.sin((yy + warp * 1.7) / 3.7)
        planks = np.where((yy % 420) < 5, -45, 0)
        base = np.array([134, 94, 62], np.float32)
    elif kind == "cloth":
        grain = 11 * np.sin(xx / 2.1) * np.sin(yy / 2.1)
        planks = np.where(((xx // 90) + (yy // 90)) % 2 == 0, 16, -10)
        base = np.array([86, 104, 122], np.float32)
    else:
        grain = smooth_noise(rng, height, width, 5, 26)
        planks = smooth_noise(rng, height, width, 120, 24)
        base = np.array([112, 111, 108], np.float32)
    return np.clip(base[None, None] + (grain + planks)[..., None], 0, 255)


def homography(src, dst) -> np.ndarray:
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    return np.append(np.linalg.solve(np.array(rows, float), np.array(rhs, float)), 1).reshape(3, 3)


def sample(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    height, width = a.shape[:2]
    x, y = np.clip(x, 0, width - 1.001), np.clip(y, 0, height - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[..., None].astype(np.float32), (y - y0)[..., None].astype(np.float32)
    return ((a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx) * (1 - fy) + (a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx) * fy)


def photograph(sheet: Image.Image, key: str, q: dict) -> Image.Image:
    """A sheet on a table seen by a phone: perspective, curl, creases, light, blur, noise."""
    rng = np.random.default_rng(random.Random(f"{SEED}:photo:{key}").randrange(2**32))
    width, height = q["size"]
    # Slight softening before resampling keeps thin strokes from aliasing.
    paper = 247 - (255 - np.asarray(sheet.filter(ImageFilter.GaussianBlur(0.5))).astype(np.float32)) * 0.9
    ph, pw = paper.shape[:2]
    corners = [(x * width, y * height) for x, y in q["corners"]]
    back = homography(corners, [(0, 0), (1, 0), (1, 1), (0, 1)])
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    w = back[2, 0] * xx + back[2, 1] * yy + back[2, 2]
    u = (back[0, 0] * xx + back[0, 1] * yy + back[0, 2]) / w
    v = (back[1, 0] * xx + back[1, 1] * yy + back[1, 2]) / w
    # The sheet does not lie flat: gentle curl plus a bend at every fold.
    phase = rng.uniform(0, 3)
    v2 = v + 0.0045 * np.sin(math.pi * u * 1.6 + phase)
    u2 = u + 0.0035 * np.sin(math.pi * v * 1.9 + phase)
    relief = 0.05 * np.sin(math.pi * u * 1.6 + phase) + 0.04 * np.sin(math.pi * v * 1.9 + phase)
    for crease in q["creases"]:
        axis, at = crease[0], float(crease[1:])
        t = (v if axis == "h" else u) - at + 0.004 * np.sin(9 * (u if axis == "h" else v))
        relief += 0.10 * np.sign(t) * np.exp(-np.abs(t) / 0.05) - 0.20 * np.exp(-((t / 0.0022) ** 2))
        bend = 0.0035 * np.exp(-np.abs(t) / 0.03)
        if axis == "h":
            u2 = u2 + bend
        else:
            v2 = v2 + bend
    inside = (u2 >= 0) & (u2 <= 1) & (v2 >= 0) & (v2 <= 1)
    page = sample(paper, u2 * (pw - 1), v2 * (ph - 1)) * (1 + relief[..., None])
    # Soft contact shadow of the sheet on the table.
    mask = Image.fromarray((inside * 255).astype(np.uint8))
    halo = np.asarray(ImageChops.offset(mask, 10, 14).filter(ImageFilter.GaussianBlur(16))).astype(np.float32) / 255
    scene = tabletop(q["table"], height, width, rng) * (1 - 0.55 * halo[..., None])
    edge = np.asarray(mask.filter(ImageFilter.GaussianBlur(0.8))).astype(np.float32)[..., None] / 255
    scene = scene * (1 - edge) + page * edge
    # Uneven light: one bright side, falloff, and the shadow of a hand or a phone.
    lx, ly = q["light"]
    distance = np.hypot(xx / width - lx, yy / height - ly)
    light = 1.05 - q["shade"] * np.clip(distance / 1.15, 0, 1) ** 1.3
    hx, hy, radius = q["hand"]
    blob = ((xx / width - hx) / radius) ** 2 + ((yy / height - hy) / (radius * 0.75)) ** 2
    light *= 1 - 0.30 / (1 + np.exp((blob - 1) * 14))
    scene = scene * light[..., None] * np.array([q["warm"], 1.0, 2 - q["warm"]], np.float32)
    img = Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(q["blur"]))
    length, angle = q["motion"]  # hand shake
    total = np.zeros((height, width, 3), np.float32)
    steps = length + 1
    for i in range(steps):
        shift = (i / (steps - 1) - 0.5) * length
        dx, dy = shift * math.cos(math.radians(angle)), shift * math.sin(math.radians(angle))
        total += np.asarray(img.transform(img.size, Image.AFFINE, (1, 0, dx, 0, 1, dy), Image.BILINEAR)).astype(np.float32)
    total /= steps
    total += rng.normal(0, q["noise"], (height, width))[..., None] + rng.normal(0, q["noise"] * 0.4, total.shape)
    return Image.fromarray(np.clip(total, 0, 255).astype(np.uint8))


def jpeg(img: Image.Image, quality: int, sideways: bool = False) -> bytes:
    buffer = io.BytesIO()
    extra = {}
    if sideways:  # the phone was turned: pixels stored rotated, orientation in EXIF
        img = img.transpose(Image.ROTATE_90)
        exif = Image.Exif()
        exif[0x0112] = 6
        extra["exif"] = exif.tobytes()
    img.save(buffer, "JPEG", quality=quality, **extra)
    return buffer.getvalue()


def render(key: str, quality: str, fmt: str, pdf: bytes, page: Sheet, who: dict) -> bytes:
    if quality == "digital":
        return pdf
    if quality == "scan":
        q = SCANS[key]
        images = [flatbed(i, key, q) for i in printed_pages(pdf, page, who, q["dpi"], key, q["marks"])]
        assert len(images) == 1
        buffer = io.BytesIO()
        if fmt == "png":
            images[0].save(buffer, "PNG", optimize=True)
            return buffer.getvalue()
        data = jpeg(images[0], q["quality"])
        if fmt == "jpg":
            return data
        size = (images[0].width * 72 / q["dpi"], images[0].height * 72 / q["dpi"])
        canvas = Canvas(buffer, pagesize=size, invariant=1)
        canvas.drawImage(ImageReader(io.BytesIO(data)), 0, 0, *size)
        canvas.showPage()
        canvas.save()
        return buffer.getvalue()
    q = PHOTOS[key]
    sheet = printed_pages(pdf, page, who, 190, key, q["marks"])[0]
    return jpeg(photograph(sheet, key, q), q["quality"], q.get("exif", False))


# ---------------------------------------------------------------- truth

FIELDS = tuple(Document.model_fields)
ISSUES = {"total": "total_mismatch", "code": "bad_code", "other": "unsupported_type", "line": "line_amount_mismatch",
          "number": "missing_field", "duplicate": "duplicate"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "holdout")
    parser.add_argument("--clean", type=Path, help="also save the undamaged vector pages here")
    args = parser.parse_args()
    for family, files in FAMILIES.items():
        for suffix, name in zip(("", "-b"), files):
            pdfmetrics.registerFont(TTFont(family + suffix, str(font_path(name))))

    samples = args.out / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    for old in samples.glob("hold_*"):
        old.unlink()

    order = [s[0] for s in SPECS]
    random.Random(f"{SEED}:names").shuffle(order)
    first, second = sorted((order.index("h06"), order.index("h15")))  # the original comes before its duplicate
    order[first], order[second] = "h06", "h15"

    specs, contents, records = {s[0]: s for s in SPECS}, {}, []
    for spec in SPECS:
        source = (spec[-1] or "").partition(":")[2]
        contents[spec[0]] = contents[source] if source else make_content(spec)
    for position, key in enumerate(order, 1):
        _, quality, layout, fmt, *_, defect = specs[key]
        d = contents[key]
        page = LAYOUTS[layout](d)
        pdf = page.finish()
        name = f"hold_{position:03d}.{fmt}"
        (samples / name).write_bytes(render(key, quality, fmt, pdf, page, d["s"]))
        if args.clean:
            args.clean.mkdir(parents=True, exist_ok=True)
            (args.clean / f"{name}.pdf").write_bytes(pdf)
        issue = ISSUES[defect.partition(":")[0]] if defect else None
        records.append({
            "file": name, "split": "holdout", "quality": quality, "layout": f"holdout_{layout}",
            "expected": Document.model_validate({f: d[f] for f in FIELDS}).model_dump(mode="json"),
            "expected_status": "review" if issue else "accepted", "expected_issues": [issue] if issue else [],
        })
    note = ("Fully synthetic data: every company, person, code, IBAN and amount is invented. Values are what is printed on the "
            "page, including seeded errors. Prices and sums printed only with VAT are null, because the schema asks for them without VAT.")
    (args.out / "ground_truth.json").write_text(
        json.dumps({"note": note, "documents": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(records)} files written")


if __name__ == "__main__":
    main()
