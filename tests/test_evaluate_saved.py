"""Paid answers: saved one by one, reused, re-scored offline, and never above the cost cap."""

import json
import shutil

import pytest
from conftest import FakeExtractor, make_document

from docflow import evaluate, pipeline
from docflow.errors import ConfigError, PermanentError, ServiceDownError, TransientError
from docflow.evaluate import SavedAnswers, run_evaluation
from docflow.extractors import Extraction
from docflow.pipeline import Pipeline
from docflow.reader import Cell, LoadedFile, Page
from docflow.schema import Issue, IssueCode, Record

FILES = ["a.pdf", "b.pdf", "c.pdf", "d.pdf"]


class PaidExtractor(FakeExtractor):
    """Each result is (answer or error, cost)."""

    name = "claude:test"

    def extract(self, file):
        result, cost = self.results[self.calls]
        self.calls += 1
        if isinstance(result, BaseException):
            raise result
        return Extraction(result, cost)

    def worst_case_usd(self, file):
        return 0.30


@pytest.fixture
def documents():
    return {f: make_document(number=f"СФ-{i}", total=720 + i) for i, f in enumerate(FILES)}


@pytest.fixture
def run(tmp_path, settings, documents, monkeypatch):
    """Score a dataset of four documents; `run.model` is the extractor used last."""
    samples = tmp_path / "data/samples"
    samples.mkdir(parents=True)
    truth = []
    for file, document in documents.items():
        (samples / file).write_text(file)
        truth.append({
            "file": file, "split": "dev", "quality": "scan", "layout": "x", "expected_status": "accepted",
            "expected_issues": [], "expected": document.model_dump(mode="json"),
        })  # fmt: skip
    (tmp_path / "data/ground_truth.json").write_text(json.dumps({"documents": truth}))
    page = Page(None, [[Cell(0, 0, 1, 1, "text")]], "text")
    monkeypatch.setattr(pipeline, "load", lambda path, _: LoadedFile([page], path))
    monkeypatch.setattr(pipeline, "crosscheck", lambda *_: [])  # the stub text has no values to compare with
    monkeypatch.chdir(tmp_path)

    def _run(*results, folder="answers", **options):
        _run.model = PaidExtractor(*results)
        monkeypatch.setattr(evaluate, "build_extractor", lambda _: _run.model)
        saved = SavedAnswers(tmp_path / folder) if folder else None
        return run_evaluation(settings, "dev", saved=saved, **options)

    return _run


def saved_record(tmp_path, stem, folder="answers"):
    return Record.model_validate_json((tmp_path / folder / f"{stem}.json").read_bytes())


def summary(path):
    return json.loads(path.read_text())


def test_each_answer_is_on_disk_before_the_next_document(run, documents, tmp_path, monkeypatch):
    a, b, *_ = documents.values()
    on_disk, extract = [], PaidExtractor.extract

    def spy(self, file):
        on_disk.append(sorted(p.name for p in tmp_path.glob("answers/*")))
        return extract(self, file)

    monkeypatch.setattr(PaidExtractor, "extract", spy)
    with pytest.raises(ConfigError):
        run((a, 0.02), (b, 0.03), *[(ConfigError("немає коштів"), None)] * 2)
    assert on_disk[:3] == [[], ["a.json"], ["a.json", "b.json"]]
    record = saved_record(tmp_path, "b")
    assert (record.document, record.cost_usd, record.extractor) == (b, 0.03, "claude:test")
    assert [i.code for i in record.issues] == [IssueCode.TOTAL_MISMATCH] and record.seconds >= 0


def test_an_outage_stops_the_evaluation_and_is_not_an_answer(run, documents, tmp_path):
    a, b, c, d = documents.values()
    with pytest.raises(ServiceDownError) as info:
        run((a, 0.02), (ServiceDownError("503", maybe_document=True), None), (c, 0.03), (d, 0.03))
    # The worker may have read more before the queue was dropped: those answers are paid for and kept.
    answers = {p.name for p in (tmp_path / "answers").iterdir()}
    assert "a.json" in answers and "b.json" not in answers
    assert sum(info.value.counts.values()) == len(answers)
    assert not (tmp_path / "reports").exists()


def test_paid_answers_need_a_folder(run, settings):
    settings.extractor = "claude"
    with pytest.raises(ConfigError, match="--save"):
        run(folder=None)
    assert run.model.calls == 0


def test_an_interrupted_run_does_not_read_the_rest(settings, drop):
    for name in FILES:
        drop(name)
    model = PaidExtractor((KeyboardInterrupt(), None), *[(make_document(), 1)] * 3)
    with pytest.raises(KeyboardInterrupt):
        Pipeline(settings.model_copy(update={"workers": 1}), model, []).run()
    # The worker may have started one more document before the queue was dropped.
    assert model.calls <= 2


def test_repeating_a_command_only_asks_for_what_is_missing(run, documents, tmp_path):
    a, b, c, d = documents.values()
    run((a, 0.02), (c, 0.03), documents=["a", "c.pdf"])
    text = run((b, 0.04), (d, 0.05))
    assert run.model.calls == 2
    full = summary(tmp_path / "reports/eval_claude_test_dev.json")
    assert full["cost_usd"] == 0.14 and full["perfect_documents"] == [4, 4]
    assert "використано повторно: 2" in text


def test_a_failed_document_is_asked_again_and_both_tries_are_paid_for(run, documents, tmp_path):
    a = documents["a.pdf"]
    run((TransientError("збій", cost_usd=0.1), None), documents=["a"])
    assert saved_record(tmp_path, "a").cost_usd == 0.1
    run((a, 0.02), documents=["a"])
    assert saved_record(tmp_path, "a").cost_usd == pytest.approx(0.12)
    assert saved_record(tmp_path, "a").document == a


def test_offline_scoring_uses_the_current_rules_and_no_model(run, documents, tmp_path, monkeypatch):
    run(*[(d, 0.01) for d in documents.values()])
    before = summary(tmp_path / "reports/eval_claude_test_dev.json")
    new_rule = Issue(code=IssueCode.BAD_CODE, message="нове правило")
    monkeypatch.setattr(pipeline, "validate", lambda _: [new_rule])
    run(offline=True)
    assert run.model.calls == 0
    after = summary(tmp_path / "reports/eval_claude_test_dev.json")
    assert before["clean_auto_accepted"] == [1, 4] and after["clean_auto_accepted"] == [0, 4]
    same = ("extractor", "field_accuracy", "cost_usd", "median_seconds", "max_seconds")
    assert [before[k] for k in same] == [after[k] for k in same]


def test_partial_runs_leave_the_full_report_alone(run, documents, tmp_path):
    run(*[(d, 0.01) for d in documents.values()])
    report = tmp_path / "reports/eval_claude_test_dev.json"
    full = report.read_text()
    run((documents["a.pdf"], 0.01), folder="one", documents=["a"])
    run(folder="one", offline=True)  # three documents were never asked: not wrong, just not measured
    assert report.read_text() == full and len(list((tmp_path / "reports").iterdir())) == 2
    partial = summary(tmp_path / "var/reports/eval_claude_test_dev_partial.json")
    assert partial["perfect_documents"] == [1, 1]


def test_cap_stops_before_the_document_that_could_exceed_it(run, documents, tmp_path):
    a, b, c, d = documents.values()
    results = [(a, 0.10), (b, 0.30), (c, 0.10), (d, 0.10)]
    with pytest.raises(ConfigError, match="Зупинено на ліміті"):
        run(*results, max_cost=0.29)  # also before the very first call
    assert run.model.calls == 0
    text = run(*results, max_cost=0.79)
    assert run.model.calls == 3  # 0.50 spent, and one more could cost 0.30
    assert "Не прочитано 1: d.pdf" in text and not (tmp_path / "reports").exists()
    with pytest.raises(ConfigError, match="Зупинено на ліміті"):
        run((d, 0.10), max_cost=0.79, documents=["d"])  # earlier spending counts
    assert run.model.calls == 0
    run((d, 0.10), max_cost=0.80)
    assert summary(tmp_path / "reports/eval_claude_test_dev.json")["cost_usd"] == 0.6


@pytest.mark.parametrize("first", [None, PermanentError("відмова")])
def test_unknown_cost_is_charged_as_the_worst_case(run, documents, first):
    a, b, *_ = documents.values()
    text = run((first or a, None), (b, 0.01), max_cost=1.29)
    assert run.model.calls == 1
    assert "невідома для 1 з 1 документів" in text


def test_free_modes_have_no_cap(run, documents, monkeypatch):
    monkeypatch.setattr(PaidExtractor, "name", "ollama:test")
    run(*[(d, None) for d in documents.values()], max_cost=0.01)
    assert run.model.calls == 4


def test_answers_of_another_mode_or_dataset_are_refused(run, documents, tmp_path, monkeypatch):
    run((documents["a.pdf"], 0.01), documents=["a"])
    (tmp_path / "data/samples/a.pdf").write_text("another file with the same name")
    for offline in (True, False):
        with pytest.raises(ConfigError, match="стосується іншого файлу"):
            run(offline=offline)
    monkeypatch.setattr(PaidExtractor, "name", "claude:other")
    with pytest.raises(ConfigError, match="іншого режиму"):
        run(documents=["b"])
    assert run.model.calls == 0


def test_a_foreign_file_in_the_answers_folder_is_not_overwritten(run, tmp_path):
    (tmp_path / "answers").mkdir()
    (tmp_path / "answers/a.json").write_text("{}")
    with pytest.raises(ConfigError, match="Вкажіть нову теку"):
        run()
    assert run.model.calls == 0 and (tmp_path / "answers/a.json").read_text() == "{}"


@pytest.mark.parametrize("name", ["holdout", "holdout/data"])
def test_another_dataset_has_its_own_report(run, documents, tmp_path, name):
    shutil.copytree(tmp_path / "data", tmp_path / name)
    run(*[(d, 0.01) for d in documents.values()], root=tmp_path / name)
    label = name.replace("/", "_")
    assert (tmp_path / f"reports/eval_claude_test_{label}_dev.json").exists()
    assert not (tmp_path / "reports/eval_claude_test_dev.json").exists()


def test_a_byte_copy_does_not_make_a_run_partial(run, documents, tmp_path):
    truth = tmp_path / "data/ground_truth.json"
    data = json.loads(truth.read_text())
    data["documents"][3] |= {"expected_status": "duplicate_file"}
    truth.write_text(json.dumps(data))
    shutil.copy2(tmp_path / "data/samples/a.pdf", tmp_path / "data/samples/d.pdf")
    run(*[(d, 0.01) for d in list(documents.values())[:3]])
    run(offline=True)
    report = summary(tmp_path / "reports/eval_claude_test_dev.json")
    assert report["documents"] == 4 and report["file_duplicates_skipped"] == 1
    assert not (tmp_path / "var/reports").exists()


def test_zero_means_no_calls(run, documents):
    with pytest.raises(ConfigError, match="Зупинено на ліміті"):
        run(*[(d, 0) for d in documents.values()], max_cost=0)
    assert run.model.calls == 0
