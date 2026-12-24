from datetime import date
from decimal import Decimal

import pytest
from conftest import make_document

from docflow.checksums import valid_edrpou, valid_iban_ua, valid_rnokpp
from docflow.schema import IssueCode as C
from docflow.text import amount
from docflow.validate import buyer_key, dedup_key, similar_key, validate

TODAY = date(2026, 12, 1)


def codes(**changes):
    return {i.code for i in validate(make_document(**changes), TODAY)}


def test_clean_document_has_no_issues():
    assert codes() == set()


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"number": None}, C.MISSING_FIELD),
        ({"items": []}, C.MISSING_FIELD),
        ({"total": 721}, C.TOTAL_MISMATCH),
        ({"vat_amount": 102, "total": 702}, C.VAT_MISMATCH),
        ({"subtotal": 500, "vat_amount": 100, "total": 600}, C.ITEMS_SUM_MISMATCH),
        ({"due_date": date(2026, 10, 1)}, C.DATE_ORDER),
        ({"issue_date": date(2027, 1, 5), "due_date": None}, C.BAD_DATE),
        ({"issue_date": date(2016, 1, 5)}, C.BAD_DATE),
        ({"buyer_code": "99000041"}, C.BAD_CODE),
        ({"supplier_iban": "UA213223130000026007233566002"}, C.BAD_IBAN),
        ({"doc_type": "other"}, C.UNSUPPORTED_TYPE),
        ({"currency": "XYZ"}, C.BAD_CURRENCY),
        ({"vat_rate": 18, "vat_amount": 108, "total": 708}, C.BAD_VAT_RATE),
        ({"supplier_code": "99000040"}, C.SAME_PARTIES),
    ],
)
def test_each_defect_is_reported_alone(changes, expected):
    assert codes(**changes) == {expected}


def test_line_amount_mismatch():
    items = [{"name": "x", "unit": None, "quantity": 2, "unit_price": 300, "amount": 500},
             {"name": "y", "unit": None, "quantity": 1, "unit_price": 100, "amount": 100}]  # fmt: skip
    assert codes(items=items) == {C.LINE_AMOUNT_MISMATCH}


@pytest.mark.parametrize("quantity", [0, -1])
def test_zero_and_negative_amounts_need_a_human(quantity):
    # Arithmetically consistent, so no other rule would notice.
    items = [{"name": "x", "unit": None, "quantity": quantity, "unit_price": 100, "amount": 100 * quantity}]
    found = codes(items=items, subtotal=100 * quantity, vat_amount=20 * quantity, total=120 * quantity)
    assert found == {C.BAD_AMOUNT}


def test_discount_line_needs_a_human():
    items = [{"name": "x", "unit": None, "quantity": 1, "unit_price": 700, "amount": 700},
             {"name": "Знижка", "unit": None, "quantity": 1, "unit_price": -100, "amount": -100}]  # fmt: skip
    assert codes(items=items) == {C.BAD_AMOUNT}


@pytest.mark.parametrize("rate", [0, 7, 14, 20])
def test_ukrainian_vat_rates_are_accepted(rate):
    assert codes(vat_rate=rate, vat_amount=6 * rate, total=600 + 6 * rate) == set()


def test_messages_name_fields_in_ukrainian():
    (issue,) = validate(make_document(number=None), TODAY)
    assert issue.message == "Не заповнено поле «Номер» (number)"


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"due_date": date(2026, 9, 11)}, "Строк оплати 11.09.2026 раніше дати документа"),
        ({"issue_date": date(2027, 1, 5), "due_date": None}, "Дата 05.01.2027 у майбутньому"),
        ({"issue_date": date(2016, 1, 5)}, "Дата 05.01.2016 надто давня"),
    ],
)
def test_dates_in_messages_are_written_the_ukrainian_way(changes, expected):
    (issue,) = validate(make_document(**changes), TODAY)
    assert issue.message == expected


def test_half_up_rounding_is_not_a_mismatch():
    items = [{"name": "x", "unit": "кг", "quantity": 0.5, "unit_price": 0.25, "amount": 0.13}]
    assert codes(items=items, subtotal=0.13, vat_amount=0.03, total=0.16) == set()


def test_without_vat():
    assert codes(vat_rate=0, vat_amount=0, total=600) == set()


def test_checksums():
    assert valid_edrpou("99000011") and not valid_edrpou("99000012") and not valid_edrpou("9900001")
    assert valid_iban_ua("UA213223130000026007233566001") and not valid_iban_ua("DE213223130000026007233566001")
    assert not valid_rnokpp("1234567890")


def test_dedup_key_ignores_spacing_and_lookalike_letters():
    latin, cyrillic = make_document(number="PO - 12"), make_document(number="РО-12")
    assert dedup_key(latin) == dedup_key(cyrillic)
    assert dedup_key(make_document(number=None)) is None
    assert dedup_key(make_document()) != dedup_key(make_document(doc_type="delivery_note"))


def test_similar_key_ignores_only_the_number():
    assert similar_key(make_document(number="9801/10")) == similar_key(make_document(number="801/10"))
    assert similar_key(make_document()) != similar_key(make_document(total=721))
    assert similar_key(make_document(total=None)) is None


def test_unit_missing_in_one_line_only():
    items = make_document().model_dump()["items"]
    items[1]["unit"] = None
    (issue,) = validate(make_document(items=items), TODAY)
    assert (issue.code, issue.field) == (C.MISSING_FIELD, "items[1]")
    items[0]["unit"] = None  # the table has no such column
    assert validate(make_document(items=items), TODAY) == []


def test_letters_that_ukrainian_does_not_have():
    for changes, field in (
        ({"number": "СΦ-0001"}, "number"),
        ({"supplier_name": "ТОВ «Тестовый Дім»"}, "supplier_name"),
        ({"buyer_name": "ФОП Вигадана Ё. І."}, "buyer_name"),
    ):
        (issue,) = validate(make_document(**changes), TODAY)
        assert (issue.code, issue.field) == (C.SUSPECT_LETTERS, field)
    assert validate(make_document(supplier_name="ТОВ «Ґанок Їжака & Co», філія №2"), TODAY) == []


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("ТОВ «Φарба»", "схожі на українські, але чужі літери (грецька «Φ»)"),
        ("ТОВ «ΦарбаΦ і Ρис»", "схожі на українські, але чужі літери (грецькі «Φ», «Ρ»)"),
        ("ТОВ «Тестовый»", "літери, яких немає в українській абетці: «ы»"),
        (
            "ТОВ «Φарбы»",
            "схожі на українські, але чужі літери (грецька «Φ»), а також літери, яких немає в українській абетці: «ы»",
        ),
    ],
)
def test_strange_letters_are_described(name, expected):
    (issue,) = validate(make_document(supplier_name=name), TODAY)
    assert issue.message.endswith(f": {expected}")


@pytest.mark.parametrize(
    ("value", "places", "expected"),
    [("13568.52", 2, "13\u00a0568,52"), ("5", 2, "5,00"), ("1234567.125", 2, "1\u00a0234\u00a0567,125"),
     ("10.000", 0, "10"), ("0.5", 0, "0,5"), ("-100", 2, "-100,00")],
)  # fmt: skip
def test_amounts_look_ukrainian(value, places, expected):
    assert amount(Decimal(value), places) == expected


@pytest.mark.parametrize("name", ["ТОВ", "ФОП", "тов «»", "Товариство з обмеженою відповідальністю"])
def test_legal_form_alone_is_not_a_name(name):
    (issue,) = validate(make_document(supplier_name=name), TODAY)
    assert (issue.code, issue.field) == (C.MISSING_FIELD, "supplier_name")
    assert validate(make_document(supplier_name=f"{name} «Мрія»"), TODAY) == []


@pytest.mark.parametrize("code", ["00000000", "0000000000"])
def test_placeholder_code_passes_the_checksum_but_is_refused(code):
    assert codes(supplier_code=code) == {C.BAD_CODE}


def test_buyer_key_ignores_only_the_supplier():
    assert buyer_key(make_document(supplier_code="99000028")) == buyer_key(make_document())
    for change in ({"number": "2"}, {"total": 721}, {"buyer_code": "99000028"}, {"doc_type": "delivery_note"}):
        assert buyer_key(make_document(**change)) != buyer_key(make_document())
    assert buyer_key(make_document(number=None)) is None
