import json
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import httpx
import pytest
from conftest import FakeExtractor, MemorySink, make_document
from PIL import Image
from typer.testing import CliRunner

from docflow import cli, flow
from docflow.errors import ConfigError, PermanentError, ReviewError, ServiceDownError, TransientError
from docflow.extractors import Extraction
from docflow.extractors.ollama import OllamaExtractor
from docflow.logs import setup_logging
from docflow.pipeline import Pipeline
from docflow.reader import Cell, LoadedFile, Page, load
from docflow.schema import IssueCode, Status
from docflow.sinks.excel import ExcelSink
from docflow.store import Store


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)


def test_second_run_does_nothing(settings, drop):
    drop("a.pdf")
    extractor, sink = FakeExtractor(make_document()), MemorySink()
    Pipeline(settings, extractor, [sink]).run()
    # A new instance: the memory of processed files must survive a restart.
    counts = Pipeline(settings, extractor, [sink]).run()
    assert extractor.calls == 1 and len(sink.delivered) == 1
    assert counts == {"skipped": 1}


def test_identical_file_under_another_name_is_skipped(settings, drop):
    drop("a.pdf", b"same")
    drop("b.pdf", b"same")
    extractor = FakeExtractor(make_document())
    assert Pipeline(settings, extractor, []).run() == {"accepted": 1, "skipped": 1}
    assert extractor.calls == 1


def test_rescan_of_a_known_document_goes_to_review(settings, drop):
    drop("a.pdf")
    drop("b.pdf")
    pipeline = Pipeline(settings, FakeExtractor(make_document()), [])
    pipeline.run()
    (duplicate,) = pipeline.store.records(Status.REVIEW)
    assert duplicate.filename == "b.pdf"
    assert [i.code for i in duplicate.issues] == [IssueCode.DUPLICATE]


def test_transient_error_is_retried_next_run(settings, drop):
    drop("a.pdf")
    sink = MemorySink()
    pipeline = Pipeline(settings, FakeExtractor(TransientError("503"), make_document()), [sink])
    assert pipeline.run() == {"failed": 1}
    assert sink.delivered == []  # nothing is announced until there is a result
    assert pipeline.run() == {"accepted": 1, "delivered": 1}


def test_gives_up_after_max_attempts(settings, drop):
    drop("a.pdf")
    pipeline = Pipeline(settings, FakeExtractor(TransientError("503")), [])
    results = [next(iter(pipeline.run())) for _ in range(4)]
    assert results == ["failed", "failed", "review", "skipped"]


@pytest.mark.parametrize("error", [PermanentError("broken"), ZeroDivisionError("bug")])
def test_bad_document_does_not_stop_the_batch(settings, drop, error):
    settings.workers = 1
    drop("a.pdf")
    drop("b.pdf")
    assert Pipeline(settings, FakeExtractor(error, make_document()), []).run() == {"review": 1, "accepted": 1}


def test_config_error_stops_the_run_and_blames_no_document(settings, drop):
    drop("a.pdf")
    with pytest.raises(ConfigError):
        Pipeline(settings, FakeExtractor(ConfigError("bad key")), []).run()
    assert Pipeline(settings, FakeExtractor(make_document()), []).run() == {"accepted": 1}


def test_delivery_retries_then_waits_for_the_next_run(settings, drop):
    drop("a.pdf")
    sink = MemorySink(*[TransientError("down")] * 3)
    pipeline = Pipeline(settings, FakeExtractor(make_document()), [sink])
    assert pipeline.run() == {"accepted": 1, "delivery_postponed": 1}
    assert pipeline.run() == {"skipped": 1, "delivered": 1}


def test_dead_delivery_can_be_requeued(settings, drop):
    drop("a.pdf")
    sink = MemorySink(PermanentError("403"))
    pipeline = Pipeline(settings, FakeExtractor(make_document()), [sink])
    assert pipeline.run()["delivery_failed"] == 1
    assert pipeline.run() == {"skipped": 1}
    assert pipeline.store.requeue_dead() == 1
    assert pipeline.run()["delivered"] == 1


def test_low_ocr_confidence_matters_only_without_images(settings, drop):
    settings.min_ocr_confidence = 0.999
    drop("a.pdf")
    extractor = FakeExtractor(make_document())
    extractor.reads_images = False
    pipeline = Pipeline(settings, extractor, [])
    pipeline.run()
    assert [i.code for i in pipeline.store.records()[0].issues] == [IssueCode.LOW_OCR_CONFIDENCE]


def test_file_still_being_copied_is_left_alone(settings, drop):
    drop("a.pdf").touch()
    assert Pipeline(settings, FakeExtractor(make_document()), []).run() == {"settling": 1}


def test_review_from_the_command_line(settings, drop, monkeypatch):
    drop("a.pdf")
    sink = MemorySink()
    pipeline = Pipeline(settings, FakeExtractor(make_document(total=721)), [sink])
    pipeline.run()
    doc_id = pipeline.store.records()[0].doc_id[:12]
    monkeypatch.setattr(cli, "_pipeline", lambda: pipeline)

    def call(*args):
        return CliRunner().invoke(cli.app, ["review", *args])

    assert call("approve", doc_id).exit_code == 1  # still inconsistent
    assert call("approve", doc_id, "--set", "nope=1").exit_code == 1
    assert call("approve", doc_id, "--set", "total=720").exit_code == 0
    assert call("reject", doc_id).exit_code == 1  # already decided
    assert [r.status for r in sink.delivered] == [Status.REVIEW, Status.ACCEPTED]
    assert sink.delivered[-1].document.total == 720


# --- Duplicates ---------------------------------------------------------------

def approve(pipeline, name, force=False, **changes):
    record = next(r for r in pipeline.store.records() if r.filename == name)
    document = record.document.model_copy(update=changes)
    update = {"document": document, "issues": []}
    path = pipeline.settings.inbox / name
    return pipeline.resolve(record.model_copy(update=update), path, Status.ACCEPTED, force)


def test_copy_with_a_misread_number_goes_to_review(settings, drop):
    settings.workers = 1
    drop("a.pdf")
    drop("b.pdf")
    pipeline = Pipeline(settings, FakeExtractor(make_document(number="801/10"), make_document(number="9801/10")), [])
    assert pipeline.run() == {"accepted": 1, "review": 1}
    (issue,) = pipeline.store.records(Status.REVIEW)[0].issues
    assert issue.code is IssueCode.DUPLICATE and "Можливий дублікат a.pdf" in issue.message


def test_accepting_a_duplicate_needs_force(settings, drop):
    drop("a.pdf")
    drop("b.pdf")
    pipeline = Pipeline(settings, FakeExtractor(make_document()), [])
    pipeline.run()
    with pytest.raises(ReviewError, match="a.pdf"):
        approve(pipeline, "b.pdf")
    assert pipeline.store.records(Status.REVIEW)[0].filename == "b.pdf"  # nothing was written
    saved = approve(pipeline, "b.pdf", force=True)
    assert saved.status is Status.ACCEPTED and [i.code for i in saved.issues] == [IssueCode.DUPLICATE]


def test_duplicate_created_by_a_correction_needs_force(settings, drop):
    settings.workers = 1
    drop("a.pdf")
    drop("b.pdf")
    other = make_document(number=None, total=None)
    pipeline = Pipeline(settings, FakeExtractor(make_document(), other), [])
    pipeline.run()
    with pytest.raises(ReviewError):
        approve(pipeline, "b.pdf", number="СФ-0001", total=make_document().total)


def test_original_can_be_accepted_while_its_copy_waits(settings, drop):
    drop("a.pdf")
    drop("b.pdf")
    pipeline = Pipeline(settings, FakeExtractor(make_document(due_date="2026-10-01")), [])
    assert pipeline.run() == {"review": 2}
    with pytest.raises(ReviewError):
        approve(pipeline, "b.pdf")
    assert approve(pipeline, "a.pdf").issues == []


def test_document_already_decided_elsewhere_is_not_overwritten(settings, drop):
    drop("a.pdf")
    pipeline = Pipeline(settings, FakeExtractor(make_document(total=721)), [])
    pipeline.run()
    record = pipeline.store.records()[0]
    path = settings.inbox / "a.pdf"
    pipeline.resolve(record, path, Status.REJECTED)
    with pytest.raises(ReviewError):
        pipeline.resolve(record, path, Status.ACCEPTED)
    assert pipeline.store.records()[0].status is Status.REJECTED


def test_old_state_db_is_migrated(settings, drop):
    drop("a.pdf")
    pipeline = Pipeline(settings, FakeExtractor(make_document(number="801/10")), [])
    pipeline.run()
    pipeline.store.close()
    with sqlite3.connect(settings.var / "state.db") as db:
        for index, column in (("documents_similar", "similar_key"), ("documents_buyer", "buyer_key")):
            db.execute(f"DROP INDEX {index}")
            db.execute(f"ALTER TABLE documents DROP COLUMN {column}")
        db.execute("DROP TABLE files")
    drop("b.pdf")
    pipeline = Pipeline(settings, FakeExtractor(make_document(number="9801/10")), [])
    assert pipeline.run() == {"skipped": 1, "review": 1}


# --- Inbox --------------------------------------------------------------------

def test_unsupported_file_is_shown_to_a_human(settings, drop, monkeypatch):
    drop("contract.docx")
    for junk in (".DS_Store", "~$contract.docx", "a.pdf.part", "b.crdownload", "c.tmp", "Thumbs.db"):
        drop(junk)
    monkeypatch.setattr("docflow.pipeline.load", load)
    pipeline = Pipeline(settings, FakeExtractor(make_document()), [])
    assert pipeline.run() == {"review": 1}
    (record,) = pipeline.store.records()
    assert record.filename == "contract.docx"
    assert record.issues[0].code is IssueCode.EXTRACTION_FAILED and ".docx" in record.issues[0].message


def test_file_dated_in_the_future_is_processed(settings, drop):
    path = drop("a.pdf")
    os.utime(path, (time.time() + 86400,) * 2)
    assert Pipeline(settings, FakeExtractor(make_document()), []).run() == {"accepted": 1}


def test_unreadable_file_does_not_stop_the_run(settings, drop):
    drop("a.pdf").chmod(0)
    drop("b.pdf")
    if os.geteuid() == 0:
        pytest.skip("root reads everything")
    assert Pipeline(settings, FakeExtractor(make_document()), []).run() == {"accepted": 1}


def test_unchanged_files_are_not_hashed_again(settings, drop, monkeypatch):
    path = drop("a.pdf", b"one")
    pipeline = Pipeline(settings, FakeExtractor(make_document()), [])
    pipeline.run()
    hashed = []
    real = __import__("hashlib").file_digest
    monkeypatch.setattr("hashlib.file_digest", lambda f, name: hashed.append(f.name) or real(f, name))
    assert pipeline.run() == {"skipped": 1} and hashed == []
    # Same name, size and modification time, other content: must be noticed.
    before = path.stat()
    path.write_bytes(b"two")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert pipeline.run() == {"review": 1} and len(hashed) == 1


# --- Retry --------------------------------------------------------------------

def test_exhausted_document_can_be_retried(settings, drop):
    settings.max_attempts = 1
    drop("a.pdf")
    sink = MemorySink()
    pipeline = Pipeline(settings, FakeExtractor(TransientError("503"), make_document()), [sink])
    assert pipeline.run() == {"review": 1, "delivered": 1}
    doc_id = pipeline.store.records()[0].doc_id
    assert pipeline.retry([doc_id]) == []
    assert pipeline.store.attempts(doc_id) == 0
    assert pipeline.run() == {"accepted": 1, "delivered": 1}


def test_retry_without_the_file_changes_nothing(settings, drop):
    path = drop("a.pdf")
    pipeline = Pipeline(settings, FakeExtractor(PermanentError("x")), [])
    pipeline.run()
    path.unlink()
    doc_id = pipeline.store.records()[0].doc_id
    assert pipeline.retry([doc_id]) == [doc_id]
    assert pipeline.store.records()[0].status is Status.REVIEW


# --- Delivery -----------------------------------------------------------------

class BatchSink(MemorySink):
    def __init__(self, *batch_errors, bad=()):
        super().__init__()
        self.batch_errors, self.bad, self.batches = list(batch_errors), bad, []

    def deliver(self, record):
        if record.filename in self.bad:
            raise PermanentError("bad record")
        super().deliver(record)

    def deliver_many(self, records):
        if self.batch_errors:
            raise self.batch_errors.pop(0)
        self.batches.append([r.filename for r in records])


def three_files(settings, drop, sink):
    settings.workers = 1
    documents = [make_document(number=str(n), total=720, supplier_code=c) for n, c in
                 enumerate(("99000011", "99000040", "99000034"))]  # fmt: skip
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        drop(name)
    return Pipeline(settings, FakeExtractor(*documents), [sink])


def test_several_documents_are_delivered_in_one_batch(settings, drop):
    sink = BatchSink()
    pipeline = three_files(settings, drop, sink)
    assert pipeline.run()["delivered"] == 3
    assert sink.batches == [["a.pdf", "b.pdf", "c.pdf"]] and sink.delivered == []
    assert "delivered" not in pipeline.run()


def test_refused_batch_falls_back_to_single_deliveries(settings, drop):
    sink = BatchSink(PermanentError("batch"), bad=("b.pdf",))
    counts = three_files(settings, drop, sink).run()
    assert counts["delivered"] == 2 and counts["delivery_failed"] == 1
    assert [r.filename for r in sink.delivered] == ["a.pdf", "c.pdf"]


def test_batch_waits_when_the_service_is_down(settings, drop):
    sink = BatchSink(*[TransientError("down")] * 3)
    pipeline = three_files(settings, drop, sink)
    assert pipeline.run()["delivery_postponed"] == 1
    assert pipeline.run() == {"skipped": 3, "delivered": 3}


def test_history_can_be_sent_to_a_sink_connected_later(settings, drop):
    three_files(settings, drop, MemorySink()).run()
    late = MemorySink()
    late.name = "late"
    pipeline = Pipeline(settings, FakeExtractor(make_document()), [late])
    assert "delivered" not in pipeline.run()
    assert pipeline.redeliver(["late"]) == (3, {"delivered": 3})


# --- Scheduled runs -----------------------------------------------------------

class Stop(Exception):
    pass


def test_watch_without_a_prefect_server_processes_documents(settings, drop, monkeypatch):
    drop("a.pdf")
    pauses = []

    def sleep(seconds):
        pauses.append(seconds)
        if len(pauses) == 2:
            raise Stop

    monkeypatch.setattr(flow, "get_settings", lambda: settings)
    monkeypatch.setattr(flow, "PREFECT_API_URL", type("Unset", (), {"value": staticmethod(lambda: None)}))
    monkeypatch.setattr(flow.time, "sleep", sleep)
    with pytest.raises(Stop):
        flow.serve(7)
    assert pauses == [7, 7]
    lines = [json.loads(x) for x in (settings.var / "logs" / "docflow.jsonl").read_text().splitlines()]
    assert [x["msg"] for x in lines] == ["document processed", "run finished", "run finished"]  # no doubles
    assert [r.filename for r in Store(settings.var / "state.db").records()] == ["a.pdf"]


def test_watch_loop_survives_a_failed_run_but_not_a_bad_key(settings, monkeypatch):
    results = [RuntimeError("disk"), ConfigError("bad key")]

    def run():
        raise results.pop(0)

    monkeypatch.setattr(flow.process_inbox, "fn", run)
    monkeypatch.setattr(flow.time, "sleep", lambda _: None)
    with pytest.raises(ConfigError):
        flow.loop(1)
    assert results == []


@pytest.fixture
def ollama_is_down(settings, drop, monkeypatch):
    """The real Ollama extractor; the server refuses the first `down` connections."""
    drop("a.pdf")
    monkeypatch.setattr(
        "docflow.pipeline.load", lambda *_: LoadedFile([Page(Image.new("RGB", (10, 10)), [], "ocr")])
    )
    settings.max_attempts = 1  # a single lost attempt would send the document to review
    attempts = []

    def setup(down):
        def handler(request):
            attempts.append(request)
            if len(attempts) <= down:
                raise httpx.ConnectError("refused")
            content = make_document().model_dump_json()
            return httpx.Response(200, json={"message": {"content": content}, "done_reason": "stop"})

        extractor = OllamaExtractor(settings, httpx.Client(transport=httpx.MockTransport(handler)))
        monkeypatch.setattr("docflow.pipeline.build_extractor", lambda _: extractor)
        monkeypatch.setattr(flow, "get_settings", lambda: settings)

    return setup


def log_lines(settings):
    return [json.loads(x) for x in (settings.var / "logs" / "docflow.jsonl").read_text().splitlines()]


def test_watch_waits_for_ollama_to_come_back(settings, ollama_is_down, monkeypatch):
    ollama_is_down(2)
    pauses = []

    def sleep(seconds):
        pauses.append(seconds)
        if len(pauses) == 3:
            raise Stop

    monkeypatch.setattr(flow.time, "sleep", sleep)
    with pytest.raises(Stop):
        flow.loop(1)
    messages = [x["msg"] for x in log_lines(settings)]
    assert messages == ["run stopped", "run stopped", "document processed", "run finished"]
    assert "ollama serve" in log_lines(settings)[0]["error"]
    assert [r.status for r in Store(settings.var / "state.db").records()] == [Status.ACCEPTED]


def test_task_under_prefect_logs_that_ollama_is_down(settings, ollama_is_down):
    # Prefect marks this run as failed and starts the next one on schedule.
    ollama_is_down(1)
    with pytest.raises(ConfigError):
        flow.process_inbox.fn()
    assert "ollama serve" in log_lines(settings)[0]["error"]
    assert flow.process_inbox.fn() == {"accepted": 1, "delivered": 1}


def test_single_run_stops_at_once_when_ollama_is_down(settings, ollama_is_down, monkeypatch):
    ollama_is_down(1)
    monkeypatch.setattr(cli, "_pipeline", lambda: Pipeline(settings, sinks=[]))
    result = CliRunner().invoke(cli.app, ["run"])
    assert result.exit_code == 1 and "ollama serve" in result.output


def test_decision_does_not_apply_to_a_document_processed_meanwhile(settings, drop):
    drop("a.pdf")
    pipeline = Pipeline(settings, FakeExtractor(TransientError("503"), make_document(total=721)), [])
    pipeline.run()
    seen = pipeline.store.records()[0]
    pipeline.run()  # now there is data the human has not seen
    with pytest.raises(ReviewError):
        pipeline.resolve(seen, settings.inbox / "a.pdf", Status.REJECTED)


def test_repeated_logging_setup_closes_old_files(settings):
    setup_logging(settings.var)
    old = logging.getLogger("docflow").handlers[0]
    setup_logging(settings.var)
    assert old.stream is None and len(logging.getLogger("docflow").handlers) == 2


def test_cost_of_a_failed_document(settings, drop, monkeypatch):
    errors = [PermanentError("відмова", cost_usd=0.02), TransientError("збій"), RuntimeError("x")]
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        drop(name)
    pipeline = Pipeline(settings.model_copy(update={"workers": 1}), FakeExtractor(*errors), [])
    pipeline.run()
    assert {r.filename: r.cost_usd for r in pipeline.store.records()} == {"a.pdf": 0.02, "b.pdf": None, "c.pdf": None}

    def unreadable(*_):
        raise PermanentError("порожній файл")

    drop("d.pdf")
    monkeypatch.setattr("docflow.pipeline.load", unreadable)
    record = pipeline.process_file(settings.inbox / "d.pdf", "d")
    assert record.cost_usd == 0  # it never reached the model


# --- The model is unavailable --------------------------------------------------

class ByName(FakeExtractor):
    """The answer depends on the file, not on which thread asked first."""

    def __init__(self, **answers):
        super().__init__(None)
        self.answers = answers

    def extract(self, file):
        result = self.answers[file.path.stem]
        if isinstance(result, Exception):
            raise result
        return Extraction(result)


@pytest.fixture
def by_name(drop, monkeypatch):
    page = Page(None, [[Cell(0, 0, 10, 10, "text", 0.99)]], "ocr")
    monkeypatch.setattr("docflow.pipeline.load", lambda path, _: LoadedFile([page], path))
    return ByName


def test_finished_documents_are_delivered_although_the_server_is_down(settings, drop, by_name):
    settings.workers = 1
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        drop(name)
    sink = MemorySink()
    down = ServiceDownError("down")
    pipeline = Pipeline(settings, by_name(a=make_document(), b=down, c=down), [sink])
    with pytest.raises(ServiceDownError):
        pipeline.run()
    assert [r.filename for r in sink.delivered] == ["a.pdf"]


def test_paid_answers_of_other_workers_survive_a_config_error(settings, drop, by_name):
    settings.workers = 4
    for name in ("a.pdf", "b.pdf", "c.pdf", "d.pdf"):
        drop(name)
    started = threading.Barrier(4)  # all four are being read when the first one fails

    class Together(by_name):
        def extract(self, file):
            started.wait(5)
            return super().extract(file)

    answers = {name: make_document(number=name, total=720 + i) for i, name in enumerate("bcd")}
    pipeline = Pipeline(settings, Together(a=ConfigError("bad key"), **answers), [])
    with pytest.raises(ConfigError):
        pipeline.run()
    assert sorted(r.filename for r in pipeline.store.records()) == ["b.pdf", "c.pdf", "d.pdf"]


# --- One document the server always fails on, or an outage? -----------------------

@pytest.fixture
def queue(settings, drop, by_name):
    """Run a queue of a, b, c…; those in `down` meet a server error. Returns (pipeline, counts or the error)."""

    def _run(names, down=(), **results):
        for name in names:
            if not (settings.inbox / f"{name}.pdf").exists():
                drop(f"{name}.pdf")
        answers = {n: make_document(number=n, issue_date=date(2026, 10, 1 + i)) for i, n in enumerate(names)}
        answers |= {n: ServiceDownError("Помилка 500", maybe_document=True) for n in down} | results
        pipeline = Pipeline(settings, by_name(**answers), [])
        try:
            return pipeline, dict(pipeline.run())
        except ConfigError as e:
            return pipeline, e

    return _run


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("poison", ["a", "c", "e"])
def test_a_document_the_server_always_fails_on_does_not_block_the_queue(settings, queue, workers, poison):
    settings.workers = workers
    pipeline, counts = queue("abcde", down=poison)
    assert counts == {"accepted": 4, "failed": 1}
    assert [r.filename for r in pipeline.store.records()] == [f"{n}.pdf" for n in "abcde"]
    (failed,) = pipeline.store.records(Status.FAILED)
    assert failed.filename == f"{poison}.pdf" and failed.issues[0].message == "Помилка 500 (спроба 1)"
    assert pipeline.store.attempts(failed.doc_id) == 1
    assert queue("abcde", down=poison)[1] == {"skipped": 4, "failed": 1}
    pipeline, counts = queue("abcde", down=poison)
    assert counts == {"skipped": 4, "review": 1}
    (given_up,) = pipeline.store.records(Status.REVIEW)
    assert given_up.issues[0].message == "Помилка 500 (спроба 3)"
    assert queue("abcde", down=poison)[1] == {"skipped": 5}


@pytest.mark.parametrize("workers", [1, 4])
def test_the_only_document_goes_to_a_human_after_three_server_errors(settings, queue, workers):
    settings.workers = workers
    results = [queue("a", down="a")[1] for _ in range(4)]
    assert results == [{"failed": 1}, {"failed": 1}, {"review": 1}, {"skipped": 1}]


@pytest.mark.parametrize("workers", [1, 4])
def test_an_outage_stops_the_run_and_blames_no_document(settings, queue, workers):
    settings.workers = workers
    for _ in range(4):
        pipeline, error = queue("abcde", down="abcde")
        assert isinstance(error, ServiceDownError) and pipeline.store.records() == []
        assert str(error) == "Помилка 500. Зупинено на файлах: a.pdf, b.pdf" and error.counts == {}
    assert queue("abcde")[1] == {"accepted": 5}


@pytest.mark.parametrize("workers", [1, 4])
def test_an_outage_in_the_middle_keeps_what_is_done(settings, queue, workers):
    settings.workers = workers
    pipeline, error = queue("abcd", down="bcd")
    assert isinstance(error, ServiceDownError) and error.counts == {"accepted": 1}
    assert [r.filename for r in pipeline.store.records()] == ["a.pdf"]
    assert queue("abcd")[1] == {"accepted": 3, "skipped": 1}


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("names", ["a", "abc"])
def test_no_connection_or_a_rate_limit_is_never_the_fault_of_a_document(settings, queue, workers, names):
    settings.workers = workers
    busy = ServiceDownError("Помилка 429")
    for _ in range(4):
        pipeline, error = queue(names, **dict.fromkeys(names, busy))
        assert error is busy and pipeline.store.records() == []
    if len(names) > 1:  # also right after a server error
        pipeline, error = queue(names, down="a", b=busy, c=busy)
        assert error is busy and pipeline.store.records() == []
    assert queue(names)[1] == {"accepted": len(names)}


@pytest.fixture
def broken_b(monkeypatch, by_name):
    """b.pdf cannot be opened, so the model never gets it."""
    page = Page(None, [[Cell(0, 0, 10, 10, "text", 0.99)]], "ocr")

    def load(path, _):
        if path.name == "b.pdf":
            raise PermanentError("пошкоджений")
        return LoadedFile([page], path)

    monkeypatch.setattr("docflow.pipeline.load", load)


@pytest.mark.parametrize("workers", [1, 4])
def test_a_broken_file_does_not_hide_an_outage(settings, queue, broken_b, workers):
    settings.workers = workers
    pipeline, error = queue("abc", down="ac")
    assert str(error) == "Помилка 500. Зупинено на файлах: a.pdf, c.pdf" and error.counts == {"review": 1}
    assert [r.filename for r in pipeline.store.records()] == ["b.pdf"]
    assert isinstance(queue("abc", down="ac")[1], ServiceDownError)
    assert [r.filename for r in pipeline.store.records()] == ["b.pdf"]


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("names", ["abc", "ab"])
def test_a_broken_file_does_not_save_the_document_before_it(settings, queue, broken_b, workers, names):
    settings.workers = workers
    pipeline, counts = queue(names, down="a")
    assert counts == {"review": 1, "failed": 1} | ({"accepted": 1} if "c" in names else {})
    (failed,) = pipeline.store.records(Status.FAILED)
    assert failed.filename == "a.pdf" and pipeline.store.attempts(failed.doc_id) == 1


def test_a_refused_document_also_shows_that_the_server_works(settings, queue):
    settings.workers = 1
    pipeline, counts = queue("abc", down="a", b=TransientError("збій"))
    assert counts == {"failed": 2, "accepted": 1}
    assert {pipeline.store.attempts(r.doc_id) for r in pipeline.store.records()} == {1}


@pytest.mark.parametrize("workers", [1, 4])
def test_a_bad_key_stops_at_the_first_document_and_blames_none(settings, queue, workers):
    settings.workers = workers
    bad_key = ConfigError("bad key")
    pipeline, error = queue("ab", a=bad_key, b=bad_key)
    assert error is bad_key and pipeline.store.records() == []
    # The same after a server error: a refused key says nothing about the document before it.
    pipeline, error = queue("ab", down="a", b=bad_key)
    assert error is bad_key and pipeline.store.records() == []


# --- Decisions while a run is going on --------------------------------------------

@pytest.fixture
def busy(settings, drop):
    """a.pdf waits for a human; the run that reads b.pdf does not end until told to."""
    drop("a.pdf")
    Pipeline(settings, FakeExtractor(make_document(total=721)), [MemorySink()]).run()
    drop("b.pdf")
    reading, finish = threading.Event(), threading.Event()

    class Slow(FakeExtractor):
        def extract(self, file):
            reading.set()
            finish.wait(20)
            return super().extract(file)

    with ThreadPoolExecutor(2) as pool:
        run = pool.submit(Pipeline(settings, Slow(make_document(number="2", total=720)), [MemorySink()]).run)
        assert reading.wait(5)
        try:
            yield pool, run, finish
        finally:
            finish.set()


def test_a_decision_does_not_wait_for_the_run(settings, busy):
    pool, run, finish = busy
    sink = MemorySink()
    pipeline = Pipeline(settings, FakeExtractor(None), [sink])
    saved = pool.submit(approve, pipeline, "a.pdf", total=make_document().total).result(timeout=5)
    assert saved.status is Status.ACCEPTED and [r.filename for r in sink.delivered] == ["a.pdf"]
    finish.set()
    run.result(timeout=5)
    assert {r.filename: r.status for r in pipeline.store.records()}["a.pdf"] is Status.ACCEPTED


def test_a_run_does_not_overwrite_a_decision(settings, drop):
    drop("a.pdf")
    other = Pipeline(settings, FakeExtractor(TransientError("503")), [])
    other.run()
    failed = other.store.records()[0]

    class Rejected(FakeExtractor):
        def extract(self, file):  # a human gives up on the document while it is being read once more
            other.resolve(failed, settings.inbox / "a.pdf", Status.REJECTED)
            return super().extract(file)

    pipeline = Pipeline(settings, Rejected(make_document()), [])
    pipeline.run()
    assert [r.status for r in pipeline.store.records()] == [Status.REJECTED]


def test_a_decision_made_during_its_delivery_is_delivered_next(settings, drop):
    drop("a.pdf")
    store = Store(settings.var / "state.db")

    class Slow(MemorySink):
        def deliver(self, record):
            super().deliver(record)
            if record.status is Status.REVIEW:
                store.save(
                    record.model_copy(update={"status": Status.REJECTED}), settings.inbox / "a.pdf", ["memory"],
                    seen=Status.REVIEW,
                )  # fmt: skip

    sink = Slow()
    pipeline = Pipeline(settings, FakeExtractor(make_document(total=721)), [sink])
    pipeline.run()
    pipeline.run()
    assert [r.status for r in sink.delivered] == [Status.REVIEW, Status.REJECTED]


# --- Names and copies --------------------------------------------------------------

def test_name_that_is_not_utf8_does_not_stop_the_run(settings, drop, monkeypatch):
    drop("a.pdf")
    drop("b.pdf")
    real = Path.resolve
    # Linux returns such bytes as lone surrogates; macOS cannot create the file.
    monkeypatch.setattr(Path, "resolve", lambda p, *a: Path(str(real(p, *a)).replace("a.pdf", "\udcd0.pdf")))
    settings.workers = 1
    pipeline = Pipeline(settings, FakeExtractor(make_document(), make_document(number="2", total=721)), [])
    assert sum(pipeline.run().values()) == 2
    assert pipeline.store.records()[0].filename == "a.pdf"
    assert pipeline.run() == {"skipped": 2}


def test_file_name_with_raw_bytes(settings, drop):
    try:
        drop(os.fsdecode(b"\xd0\xf5.pdf"), b"raw")
    except OSError:
        pytest.skip("this file system accepts only UTF-8 names")
    drop("b.pdf")
    sink = ExcelSink(settings.var / "out.xlsx")
    pipeline = Pipeline(settings, FakeExtractor(make_document()), [sink])
    assert pipeline.run()["delivered"] == 2
    assert {r.filename for r in pipeline.store.records()} == {"\\xd0\\xf5.pdf", "b.pdf"}


def test_copy_with_a_misread_supplier_code_goes_to_review(settings, drop):
    settings.workers = 1
    drop("a.pdf")
    drop("b.pdf")
    pipeline = Pipeline(settings, FakeExtractor(make_document(), make_document(supplier_code="99000028")), [])
    assert pipeline.run() == {"accepted": 1, "review": 1}
    (issue,) = pipeline.store.records(Status.REVIEW)[0].issues
    assert issue.code is IssueCode.DUPLICATE and "інший постачальник" in issue.message
