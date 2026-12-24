from decimal import Decimal

import pytest
from conftest import make_document
from openpyxl import load_workbook

from docflow.schema import Record, Status
from docflow.sinks import excel
from docflow.sinks.base import PermanentError, TransientError
from docflow.sinks.excel import ExcelSink


def make(letter: str, items: int = 2, **changes) -> Record:
    document = make_document(**changes)
    document.items = document.items[:items]
    return Record(
        doc_id=letter * 64, filename=f"{letter}.pdf", status=Status.ACCEPTED, extractor="fake", document=document
    )


def ids(path, sheet):
    return "".join(r[0][0] for r in load_workbook(path)[sheet].iter_rows(min_row=2, values_only=True))


def test_batch_is_one_load_and_one_save(tmp_path, monkeypatch):
    path = tmp_path / "out.xlsx"
    ExcelSink(path).deliver(make("a"))
    calls = []
    real_load, real_replace = excel.load_workbook, excel.os.replace
    monkeypatch.setattr(excel, "load_workbook", lambda *a: calls.append("load") or real_load(*a))
    monkeypatch.setattr(excel.os, "replace", lambda *a: calls.append("save") or real_replace(*a))
    ExcelSink(path).deliver_many([make("b"), make("c"), make("d")])
    assert calls == ["load", "save"]
    assert ids(path, "Документи") == "abcd" and ids(path, "Позиції") == "aabbccdd"


def test_batch_updates_in_place_and_last_version_wins(tmp_path):
    path = tmp_path / "out.xlsx"
    sink = ExcelSink(path)
    sink.deliver_many([make("a"), make("b"), make("c")])
    sink.deliver_many([make("b"), make("d"), make("b", items=1, number="=1+1", total=Decimal(5))])
    assert ids(path, "Документи") == "abcd" and ids(path, "Позиції") == "aabccdd"
    number = load_workbook(path)["Документи"]["E3"]
    assert number.value == "=1+1" and number.data_type == "s"


def test_empty_batch_writes_nothing(tmp_path):
    ExcelSink(tmp_path / "out.xlsx").deliver_many([])
    assert not list(tmp_path.iterdir())


def test_failed_batch_leaves_the_file_untouched(tmp_path, monkeypatch):
    path = tmp_path / "out.xlsx"
    sink = ExcelSink(path)
    sink.deliver(make("a"))
    before = path.read_bytes()

    real = excel.document_row
    monkeypatch.setattr(excel, "document_row", lambda r: 1 / 0 if r.doc_id[0] == "c" else real(r))
    with pytest.raises(PermanentError, match="не вдалося оновити"):
        sink.deliver_many([make("b"), make("c")])
    monkeypatch.undo()

    def busy(*_):
        raise PermissionError("busy")

    monkeypatch.setattr(excel.os, "replace", busy)
    with pytest.raises(TransientError, match="не вдалося записати"):
        sink.deliver_many([make("b"), make("c")])
    assert path.read_bytes() == before
