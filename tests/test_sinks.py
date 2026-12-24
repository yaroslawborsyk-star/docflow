import json
import logging
from datetime import date, datetime

import gspread
import httpx
import pytest
import requests
from openpyxl import load_workbook

from docflow.schema import Document, Issue, IssueCode, LineItem, Record, Status
from docflow.sinks.base import DOC_HEADERS, ITEM_HEADERS, PermanentError, TransientError, document_row
from docflow.sinks.excel import ExcelSink
from docflow.sinks.gsheets import GoogleSheetsSink
from docflow.sinks.telegram import TelegramNotifier

TOKEN = "123456:TEST-secret-token"


def make(doc_id="a" * 64, items=3, status=Status.ACCEPTED, supplier="ТОВ «Приклад»", **kw):
    document = Document(
        doc_type="invoice", number="000123", issue_date=date(2026, 3, 5), due_date=None,
        supplier_name=supplier, supplier_code="00123456", supplier_iban=None,
        buyer_name="=HYPERLINK(1)", buyer_code="0012345678", currency="UAH",
        items=[
            LineItem(name=f"+товар {i}", unit="шт", quantity=2, unit_price=5, amount=10)
            for i in range(items)
        ],
        subtotal=1000, vat_rate=20, vat_amount=200, total=1200.5,
    )
    return Record(
        doc_id=doc_id, filename="scan.pdf", status=status, document=document, **kw
    )


def failed():
    return Record(
        doc_id="f" * 64, filename="bad.pdf", status=Status.REVIEW,
        issues=[Issue(code=IssueCode.EXTRACTION_FAILED, message="-не <вдалося>")],
    )


def test_messages_are_joined_as_sentences():
    issues = [Issue(code=IssueCode.BAD_CODE, message=m) for m in ("Перше", "Друге.", "Третє")]
    assert "Перше. Друге. Третє" in document_row(make(issues=issues))


# --- Excel -------------------------------------------------------------------

def table(path, sheet):
    return [list(r) for r in load_workbook(path)[sheet].iter_rows(values_only=True)]


def test_excel_upsert_is_idempotent_and_shrinks_items(tmp_path):
    path = tmp_path / "out.xlsx"
    sink = ExcelSink(path)
    other = make("b" * 64, items=2)
    sink.deliver(make(items=3))
    sink.deliver(other)
    first = table(path, "Позиції")
    sink.deliver(other)
    assert table(path, "Позиції") == first

    sink.deliver(make(items=1, status=Status.REVIEW))
    docs, items = table(path, "Документи"), table(path, "Позиції")
    assert docs[0] == DOC_HEADERS and items[0] == ITEM_HEADERS
    assert [r[0][0] for r in docs[1:]] == ["a", "b"]
    assert [r[0][0] for r in items[1:]] == ["a", "b", "b"]
    assert docs[1][2] == "На перевірці"
    assert not list(tmp_path.glob(".*.xlsx"))


def test_excel_types_formulas_and_formatting(tmp_path):
    path = tmp_path / "out.xlsx"
    sink = ExcelSink(path)
    sink.deliver(make(status=Status.REVIEW))
    sink.deliver(failed())  # rewrites the sheet: types must survive the round trip
    book = load_workbook(path)
    sheet = book["Документи"]
    row = {h: sheet.cell(2, i) for i, h in enumerate(DOC_HEADERS, 1)}
    assert row["Номер"].value == "000123"
    assert row["Код постачальника"].value == "00123456"
    assert row["Дата"].value == datetime(2026, 3, 5)
    assert row["Разом"].value == 1200.5
    assert row["Покупець"].data_type == "s" and row["Покупець"].value == "=HYPERLINK(1)"
    assert row["ID"].fill.fgColor.rgb.endswith("FFF2CC")
    assert sheet.freeze_panes == "A2" and sheet.auto_filter.ref and sheet["A1"].font.bold
    assert all(c.data_type != "f" for s in book for r in s.iter_rows() for c in r)
    empty = [c.value for c in sheet[3]]
    assert empty[3] is None and empty[17] is None and empty[18] == "-не <вдалося>"


def test_excel_errors(tmp_path, monkeypatch):
    path = tmp_path / "out.xlsx"
    path.write_text("not a workbook")
    with pytest.raises(PermanentError):
        ExcelSink(path).deliver(make())

    def locked(*_):
        raise PermissionError("busy")

    monkeypatch.setattr("os.replace", locked)
    with pytest.raises(TransientError):
        ExcelSink(tmp_path / "new.xlsx").deliver(make())
    assert not list(tmp_path.glob(".*.xlsx"))


# --- Google Sheets ------------------------------------------------------------

class FakeSheet:
    def __init__(self, rows):
        self.row_count, self.col_count, self.rows, self.error = rows, 7, [], None

    def _check(self, **kw):
        if self.error:
            raise self.error
        if "value_input_option" in kw:
            assert kw["value_input_option"] == "RAW"

    def row_values(self, n):
        self._check()
        return list(self.rows[n - 1]) if len(self.rows) >= n else []

    def col_values(self, n):
        self._check()
        return [r[n - 1] for r in self.rows]

    def get_all_values(self, **_):
        self._check()
        return [list(r) for r in self.rows]

    def _trim(self):
        while self.rows and not any(v != "" for v in self.rows[-1]):
            self.rows.pop()

    def update(self, values, range_name, **kw):
        self._check(**kw)
        column, start = ord(range_name[0]) - ord("A"), int(range_name[1:]) - 1
        if column:  # one more column next to the existing ones
            assert column < self.col_count, "exceeds grid limits"
            self.rows = [r + new for r, new in zip(self.rows, values, strict=True)]
            return
        assert start + len(values) <= self.row_count, "exceeds grid limits"
        self.rows[start : start + len(values)] = [list(r) for r in values]
        self._trim()

    def append_rows(self, values, **kw):
        self._check(**kw)
        self.rows += [list(r) for r in values]
        self.row_count = max(self.row_count, len(self.rows))

    def resize(self, rows=None, cols=None):
        self.row_count, self.col_count = rows or self.row_count, cols or self.col_count

    def freeze(self, rows):
        pass

    def format(self, *_):
        pass


class FakeBook:
    def __init__(self):
        self.sheets = {}

    def worksheet(self, title):
        if title not in self.sheets:
            raise gspread.WorksheetNotFound(title)
        return self.sheets[title]

    def add_worksheet(self, title, rows, cols):
        self.sheets[title] = FakeSheet(rows)
        return self.sheets[title]


class FakeClient:
    def __init__(self):
        self.book = FakeBook()

    def open_by_key(self, _):
        return self.book


def gsink():
    client = FakeClient()
    return GoogleSheetsSink("id", "unused.json", client=client), client.book


def test_gsheets_upsert_and_item_replacement():
    sink, book = gsink()
    sink.deliver(make(items=3))
    sink.deliver(make("b" * 64, items=2))
    docs, items = book.sheets["Документи"], book.sheets["Позиції"]
    snapshot = (list(docs.rows), list(items.rows))
    sink.deliver(make("b" * 64, items=2))
    assert (docs.rows, items.rows) == snapshot

    sink.deliver(make(items=1))
    assert [r[0][0] for r in items.rows[1:]] == ["b", "b", "a"]
    sink.deliver(make(items=0))
    assert [r[0][0] for r in items.rows[1:]] == ["b", "b"]
    assert len(docs.rows) == 3

    row = dict(zip(DOC_HEADERS, docs.rows[1]))
    assert row["Номер"] == "000123" and row["Дата"] == "2026-03-05"
    assert row["Покупець"] == "=HYPERLINK(1)" and row["Строк оплати"] == ""


def test_gsheets_grows_grid_and_handles_missing_document():
    sink, book = gsink()
    sink.deliver(make(items=1))
    items = book.sheets["Позиції"]
    items.row_count = 2
    sink.deliver(make(items=4))
    assert len(items.rows) == 5 and items.row_count == 5
    sink.deliver(failed())
    assert book.sheets["Документи"].rows[-1][3] == ""


def test_tables_made_before_the_status_column_are_upgraded(tmp_path):
    path = tmp_path / "out.xlsx"
    excel, (gsheets, google) = ExcelSink(path), gsink()
    for sink in (excel, gsheets):
        sink.deliver(make(items=2))
        sink.deliver(make("b" * 64, items=1, status=Status.REVIEW))
    book = load_workbook(path)
    book["Позиції"].delete_cols(8)
    book.save(path)
    sheet = google.sheets["Позиції"]
    sheet.rows = [r[:7] for r in sheet.rows]
    gsheets._sheets.clear()

    for sink in (excel, gsheets):
        sink.deliver(make("c" * 64, items=1))
    expected = ["Статус", "Прийнято", "Прийнято", "На перевірці", "Прийнято"]
    assert [r[-1] for r in table(path, "Позиції")] == expected == [r[-1] for r in sheet.rows]
    assert table(path, "Позиції")[0] == ITEM_HEADERS == sheet.rows[0]


def test_unwritable_characters_are_dropped(tmp_path):
    path = tmp_path / "out.xlsx"
    record = make(supplier="Мр\ufffeі\uffffя\x0b")
    ExcelSink(path).deliver(record)
    assert "Мрія" in table(path, "Документи")[1]
    lone = record.model_copy(update={"filename": "\ud800a.pdf"})
    ExcelSink(path).deliver(lone)
    assert table(path, "Документи")[1][1] == "a.pdf"


def api_error(status, message="boom", headers=None):
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers or {})
    response._content = json.dumps({"error": {"code": status, "message": message}}).encode()
    return gspread.exceptions.APIError(response)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (api_error(429), TransientError),
        (api_error(408), TransientError),
        (api_error(503), TransientError),
        (api_error(403, "User rate limit exceeded"), TransientError),
        (api_error(400), PermanentError),
        (api_error(403, "no access"), PermanentError),
        (requests.ConnectionError(), TransientError),
        (requests.Timeout(), TransientError),
        (FileNotFoundError("google.json"), PermanentError),
    ],
)
def test_gsheets_error_mapping(error, expected):
    sink, book = gsink()
    sink.deliver(make())
    book.sheets["Позиції"].error = error
    with pytest.raises(expected):
        sink.deliver(make())


def test_gsheets_retry_after():
    sink, book = gsink()
    sink.deliver(make())
    book.sheets["Позиції"].error = api_error(429, headers={"Retry-After": "7"})
    with pytest.raises(TransientError) as info:
        sink.deliver(make())
    assert info.value.retry_after == 7


# --- Telegram -----------------------------------------------------------------

def notifier(handler):
    return TelegramNotifier(TOKEN, "42", httpx.Client(transport=httpx.MockTransport(handler)))


def capture(record):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True})

    notifier(handler).deliver(record)
    return sent[0]


def test_telegram_messages_are_escaped():
    accepted = capture(make(supplier="<b>A&B</b>"))
    assert accepted["parse_mode"] == "HTML" and accepted["chat_id"] == "42"
    assert "&lt;b&gt;A&amp;B&lt;/b&gt;" in accepted["text"]
    assert "000123" in accepted["text"] and "1\u00a0200,50 UAH" in accepted["text"]
    assert "review show" not in accepted["text"]
    review = capture(failed())["text"]
    assert "-не &lt;вдалося&gt;" in review
    assert f"docflow review show {'f' * 12}</code>" in review


@pytest.mark.parametrize(
    ("status", "expected"), [(429, TransientError), (502, TransientError), (401, PermanentError)]
)
def test_telegram_error_mapping(status, expected):
    def handler(request):
        return httpx.Response(
            status,
            json={"ok": False, "description": f"bad {TOKEN}", "parameters": {"retry_after": 3}},
        )

    with pytest.raises(expected) as info:
        notifier(handler).deliver(make())
    assert TOKEN not in str(info.value)
    if status == 429:
        assert info.value.retry_after == 3


def test_telegram_token_never_leaks(caplog):
    def boom(request):
        raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

    with pytest.raises(TransientError) as info:
        notifier(boom).deliver(make())
    assert TOKEN not in str(info.value)
    assert info.value.__context__ is None and info.value.__cause__ is None

    with caplog.at_level(logging.DEBUG):
        capture(make())
    assert "HTTP Request" in caplog.text and TOKEN not in caplog.text


def test_error_messages_are_in_ukrainian():
    with pytest.raises(PermanentError, match="Telegram відповів помилкою 400: chat not found"):
        notifier(lambda _: httpx.Response(400, json={"ok": False, "description": "chat not found"})).deliver(make())
    sink, book = gsink()
    sink.deliver(make())
    book.sheets["Позиції"].error = api_error(403, "no access")
    with pytest.raises(PermanentError, match="Google Sheets відповів помилкою 403: no access"):
        sink.deliver(make())
