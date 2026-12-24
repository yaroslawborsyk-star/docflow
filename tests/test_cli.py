import logging
import re

import pytest
from conftest import FakeExtractor, MemorySink, make_document
from openpyxl import load_workbook
from typer.testing import CliRunner

from docflow import cli
from docflow.config import Settings
from docflow.errors import ConfigError, PermanentError, TransientError
from docflow.logs import ConsoleFormatter
from docflow.pipeline import Pipeline
from docflow.schema import Status
from docflow.sinks.excel import ExcelSink

FIELDS = {
    "doc_type": "invoice", "number": "СФ-0001", "issue_date": "2026-10-14", "supplier_name": "ТОВ «Мрія»",
    "supplier_code": "99000011", "buyer_name": "ФОП Вигадана О. І.", "currency": "UAH",
    "items": '[{"name": "Папір", "unit": "шт", "quantity": 2, "unit_price": 300, "amount": 600}]',
    "subtotal": "600", "vat_rate": "20", "vat_amount": "120", "total": "720",
}  # fmt: skip


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)


@pytest.fixture
def start(settings, drop, monkeypatch):
    """Process one file and return (pipeline, its short id)."""

    def _start(*results, sinks=()):
        drop("a.pdf")
        pipeline = Pipeline(settings, FakeExtractor(*results), list(sinks))
        pipeline.run()
        monkeypatch.setattr(cli, "_pipeline", lambda: pipeline)
        return pipeline, pipeline.store.records()[0].doc_id[:12]

    return _start


def call(*args, code=0):
    result = CliRunner().invoke(cli.app, args)
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    assert result.exit_code == code, result.output
    return " ".join(result.output.split())


def sets(**fields):
    return [part for k, v in fields.items() for part in ("--set", f"{k}={v}")]


def test_document_text_is_not_markup(start):
    start(make_document(supplier_name="ТОВ [/Мрія] [red]x[/red]", total=721))
    assert "[/Мрія]" in call("review", "list")
    assert "[/нема]" in call("review", "show", "[/нема]", code=1)


def test_missing_data_can_be_typed_in(start):
    pipeline, doc_id = start(PermanentError("порожній файл"))
    assert "review retry" in call("review", "approve", doc_id, code=1)
    assert "doc_type" in call("review", "approve", doc_id, *sets(number="1"), code=1)
    wrong = {**FIELDS, "total": "721"}
    assert "Разом має бути 720,00" in call("review", "approve", doc_id, *sets(**wrong), code=1)
    text = call("review", "approve", doc_id, *sets(**FIELDS))
    assert "Прийнято" in text and "Знято зауваження: порожній файл" in text
    assert pipeline.store.records(Status.ACCEPTED)[0].document.total == 720


def test_approve_names_the_ocr_warning_it_dismisses(settings, start, monkeypatch):
    settings.min_ocr_confidence = 0.999
    monkeypatch.setattr(FakeExtractor, "reads_images", False)
    _, doc_id = start(make_document())
    assert "Знято зауваження: Впевненість OCR 0,99" in call("review", "approve", doc_id)


def test_duplicate_needs_force(start, drop):
    pipeline, _ = start(make_document())
    drop("b.pdf")
    pipeline.run()
    doc_id = pipeline.store.records(Status.REVIEW)[0].doc_id[:12]
    assert "Такий документ уже є: a.pdf" in call("review", "approve", doc_id, code=1)
    assert "Прийнято попри зауваження: Такий документ" in call("review", "approve", doc_id, "--force")


@pytest.mark.parametrize(
    ("field", "expected"),
    [("items=[bad", "JSON"), ("items=5", "«Позиції»"), ('items=[{"name": "x"}]', "items.0.unit"),
     ("total=abc", "«Разом» (total): неправильне значення abc"), ("nope=1", "Невідоме поле")],
)  # fmt: skip
def test_bad_value_is_explained(start, field, expected):
    _, doc_id = start(make_document(total=721))
    assert expected in call("review", "approve", doc_id, "--set", field, code=1)


def test_retry(start, drop):
    pipeline, doc_id = start(PermanentError("x"), make_document())
    call("review", "retry", code=1)
    assert "наступного запуску" in call("review", "retry", "--failed")
    assert "Таких документів немає" in call("review", "retry", "--failed")
    assert pipeline.run()["accepted"] == 1
    assert "не чекає" in call("review", "retry", doc_id, code=1)


def test_retry_explains_a_missing_file(settings, start):
    _, doc_id = start(PermanentError("x"))
    (settings.inbox / "a.pdf").unlink()
    assert "a.pdf" in call("review", "retry", doc_id, code=1)


@pytest.mark.parametrize("command", ["approve", "reject"])
@pytest.mark.parametrize(
    ("errors", "expected"),
    [([PermanentError("403")], "docflow redeliver"), ([TransientError("503")] * 3, "тимчасово недоступний")],
)
def test_failed_delivery_of_a_decision_is_reported(settings, start, command, errors, expected):
    sink = MemorySink()
    _, doc_id = start(make_document(due_date="2026-10-01"), sinks=[sink])
    sink.errors = list(errors)
    extra = ["--force"] if command == "approve" else []
    assert expected in call("review", command, doc_id, *extra)


def test_redeliver_all_skips_messengers_unless_asked(start):
    table, chat = MemorySink(), MemorySink()
    table.name, chat.name, chat.notifies = "excel", "telegram", True
    start(make_document(), sinks=[table, chat])
    assert "доставлено: 1" in call("redeliver", "--all")
    assert (len(table.delivered), len(chat.delivered)) == (2, 1)
    call("redeliver", "--all", "--sink", "telegram")
    assert (len(table.delivered), len(chat.delivered)) == (2, 2)
    assert "Доступні: excel, telegram" in call("redeliver", "--all", "--sink", "foo", code=1)
    call("redeliver", "--sink", "excel", code=1)


def test_evaluate_explains_bad_options(settings, monkeypatch):
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "setup_logging", lambda _: None)
    assert "dev, test, all" in call("evaluate", "--split", "foo", code=1)
    assert "baseline" in call("evaluate", "--extractor", "foo", code=1)
    assert "Немає теки" in call("evaluate", "--answers", "нема", code=1)
    assert "не поєднується" in call("evaluate", "--answers", "data", "--save", "x", code=1)
    assert "лише в режимі claude" in call("evaluate", "--max-cost", "1", code=1)
    assert "немає: doc_999" in call("evaluate", "--split", "dev", "--doc", "doc_999", code=1)
    assert "Не вдалося прочитати" in call("evaluate", "--data", "нема", code=1)


@pytest.mark.parametrize("by_option", [True, False])
def test_evaluate_in_claude_mode_needs_a_folder_for_the_answers(settings, monkeypatch, by_option):
    asked = []
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "setup_logging", lambda _: None)
    monkeypatch.setattr("docflow.evaluate.build_extractor", asked.append)
    if not by_option:
        settings.extractor = "claude"
    text = call("evaluate", "--split", "dev", *(["--extractor", "claude"] if by_option else []), code=1)
    assert "вкажіть теку для відповідей: --save ТЕКА" in text and asked == []


def test_evaluate_passes_every_option_on(settings, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "setup_logging", lambda _: None)
    monkeypatch.setattr("docflow.evaluate.run_evaluation", lambda *args: seen.append(args) or "готово")
    options = ["--save", str(tmp_path / "a"), "--doc", "1", "--doc", "2", "--max-cost", "0.5", "--data", "other"]
    call("evaluate", "--extractor", "claude", "--split", "dev", *options)
    used, split, errors, data, saved, offline, documents, max_cost = seen[0]
    assert (used.extractor, split, errors, str(data), offline) == ("claude", "dev", False, "other", False)
    assert (saved.folder, documents, max_cost) == (tmp_path / "a", ["1", "2"], 0.5)
    (tmp_path / "a").mkdir()
    call("evaluate", "--answers", str(tmp_path / "a"))
    assert seen[1][4].folder == tmp_path / "a" and seen[1][5] is True


def test_bad_setting_is_named_without_its_value(monkeypatch):
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None, DOCFLOW_WORKERS="sekret"))
    text = call("status", code=1)
    assert "DOCFLOW_WORKERS" in text and "sekret" not in text


def test_bad_key_stops_watch_with_a_message(settings, monkeypatch):
    def serve(_):
        raise ConfigError("ключ недійсний")

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr("docflow.flow.serve", serve)
    assert "ключ недійсний" in call("watch", code=1)


def test_a_stopped_run_says_what_was_done(settings, start, drop):
    pipeline, _ = start(make_document(), sinks=[MemorySink()])
    drop("b.pdf")
    drop("c.pdf")
    settings.workers = 1
    pipeline.extractor.results = [make_document(number="2", total=721), ConfigError("ключ недійсний")]
    text = call("run", code=1)
    assert text.endswith("До зупинки: на перевірку: 1 · вже оброблено раніше: 1 · доставлено: 1 ключ недійсний")
    text = call("run", code=1)
    assert text.endswith("До зупинки: нових документів не оброблено · вже оброблено раніше: 2 ключ недійсний")


def test_a_stopped_watch_and_evaluation_say_what_was_done(settings, monkeypatch):
    error = ConfigError("ключ недійсний")
    error.counts = {"accepted": 2, "review": 1, "skipped": 1}

    def stop(*_):
        raise error

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "setup_logging", lambda _: None)
    monkeypatch.setattr("docflow.flow.serve", stop)
    monkeypatch.setattr("docflow.evaluate.run_evaluation", stop)
    text = call("watch", code=1)
    assert text == "До зупинки: прийнято: 2 · на перевірку: 1 · вже оброблено раніше: 1 ключ недійсний"
    assert call("evaluate", code=1) == "До зупинки оброблено документів: 3 ключ недійсний"


def test_counts_are_in_ukrainian(start):
    start(make_document())
    text = call("run") + call("status")
    assert "вже оброблено раніше: 1" in text and "Прийнято 1" in text
    assert not re.search("[a-z]", text)


@pytest.mark.parametrize("decision", ["reject", "approve"])
def test_document_whose_file_vanished_before_the_retry_has_a_way_out(settings, start, decision):
    pipeline, doc_id = start(PermanentError("x"))
    call("review", "retry", doc_id)
    assert "повторну" in call("review", "list")
    (settings.inbox / "a.pdf").unlink()
    pipeline.run()
    text = call("review", "list")
    assert doc_id in text and "поверніть" in text
    assert "a.pdf" in call("review", "retry", doc_id, code=1)
    call("review", decision, doc_id, *(sets(**FIELDS) if decision == "approve" else []))
    assert doc_id not in call("review", "list")
    assert pipeline.store.records()[0].status is (Status.ACCEPTED if decision == "approve" else Status.REJECTED)


def test_accepted_document_can_be_corrected(settings, start):
    table = settings.var / "out.xlsx"
    pipeline, doc_id = start(make_document(), sinks=[ExcelSink(table)])
    assert "і так чекає" not in call("review", "reopen", doc_id)
    assert "і так чекає" in call("review", "reopen", doc_id, code=1)
    assert "a.pdf" in call("review", "list")
    call("review", "approve", doc_id, "--set", "buyer_name=ТОВ «Інша Мрія»")
    book = load_workbook(table)
    (row,) = book["Документи"].iter_rows(min_row=2, values_only=True)
    assert "ТОВ «Інша Мрія»" in row and "Прийнято" in row
    assert [r[-1] for r in book["Позиції"].iter_rows(min_row=2, values_only=True)] == ["Прийнято"] * 2
    call("review", "reopen", doc_id)
    call("review", "reject", doc_id)
    assert pipeline.store.records()[0].status is Status.REJECTED


def test_reopening_is_not_blocked_by_a_known_copy(start, drop):
    pipeline, doc_id = start(make_document())
    drop("b.pdf")
    pipeline.run()
    call("review", "reopen", doc_id)
    assert next(r for r in pipeline.store.records() if r.filename == "a.pdf").issues == []


def test_demo_does_not_take_fresh_copies_for_unfinished_ones(settings, start, tmp_path, monkeypatch):
    start(make_document())
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "b.pdf").write_text("new")  # just cloned: the file is younger than two seconds
    monkeypatch.setattr(cli, "_settings", lambda: settings)
    text = call("demo", "--source", str(samples))
    assert "на перевірку: 1" in text and "копіюється" not in text  # to review as a copy of a.pdf


def test_run_says_that_files_are_still_being_copied(settings, start):
    start(make_document())
    (settings.inbox / "b.pdf").write_text("new")
    assert "ще копіюється, буде під час наступного запуску: 1" in call("run")


def test_document_cannot_control_the_terminal(settings, start):
    evil = "\x1b]0;pwned\x07\x1b[2J\x9b31mТОВ «Мрія»"
    pipeline, doc_id = start(make_document(supplier_name=evil, total=721))
    for command in (("list",), ("show", doc_id), ("approve", doc_id, "--set", f"total={evil}")):
        result = CliRunner().invoke(cli.app, ["review", *command])
        assert not re.search("[\x07\x1b\x9b]", result.output)
    record = logging.LogRecord("docflow", logging.INFO, "", 0, evil, (), None)
    assert not re.search("[\x07\x1b\x9b]", ConsoleFormatter().format(record))
