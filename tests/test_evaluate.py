"""The report itself, on a tiny made-up truth file: no OCR and no real samples."""

import json
import os

import pytest
from conftest import FakeExtractor, make_document

from docflow import evaluate, pipeline
from docflow.errors import ConfigError
from docflow.reader import Cell, LoadedFile, Page


@pytest.fixture
def evaluation(tmp_path, settings, monkeypatch):
    """Four documents, one of them in dev. The extractor makes a mistake in the last one."""
    good = make_document()
    # The total is wrong in the document itself; the second one also has a bad supplier code.
    defect = make_document(number="СФ-0002", total=999)
    two_defects = make_document(number="СФ-0003", total=999, supplier_code="99000012")
    rows = [
        ("1.pdf", "dev", "layout_a", good, "accepted", []),
        ("2.pdf", "test", "layout_a", defect, "review", ["total_mismatch"]),
        ("3.pdf", "test", "layout_b", two_defects, "review", ["total_mismatch"]),
        ("4.pdf", "test", "layout_b", make_document(number="СФ-0004"), "accepted", []),
    ]
    truth = [
        {
            "file": file, "split": split, "quality": "scan", "layout": layout, "expected_status": status,
            "expected_issues": issues, "expected": document.model_dump(mode="json"),
        }
        for file, split, layout, document, status, issues in rows
    ]  # fmt: skip
    samples = tmp_path / "data/samples"
    samples.mkdir(parents=True)
    for file, *_ in rows:
        (samples / file).write_text(file)
        os.utime(samples / file, (0, 0))  # fresh files would count as still being copied
    (tmp_path / "data/ground_truth.json").write_text(json.dumps({"documents": truth}))

    answers = {file: document for file, _, _, document, *_ in rows}
    answers["4.pdf"] = make_document(number="СФ-0009")

    class Extractor(FakeExtractor):
        def extract(self, file):
            self.results = [answers[file.pages[0].rows[0][0].text]]
            return super().extract(file)

    page = lambda path, _: LoadedFile([Page(None, [[Cell(0, 0, 1, 1, path.name)]], "text")], path)  # noqa: E731
    monkeypatch.setattr(pipeline, "load", page)
    monkeypatch.setattr(pipeline, "crosscheck", lambda *_: [])  # the stub text has no values to compare with
    monkeypatch.chdir(tmp_path)

    def run(split, name="baseline"):
        extractor = Extractor(None)
        extractor.name = name
        monkeypatch.setattr(evaluate, "build_extractor", lambda _: extractor)
        text = evaluate.run_evaluation(settings, split)
        return text, {p.name: p for p in (tmp_path / "reports").iterdir()}

    return run


def test_known_and_new_layouts_are_reported_apart(evaluation):
    text, files = evaluation("test")
    layouts = json.loads(files["eval_baseline_test.json"].read_text())["by_layout"]
    assert layouts["known"]["documents"] == 1 and layouts["new"]["documents"] == 2
    ok, n = layouts["known"]["field_accuracy"]
    assert ok == n
    ok, n = layouts["new"]["field_accuracy"]
    assert ok == n - 1  # the wrong number in 4.pdf
    assert "| знайомі макети | 1 | 100.0%" in text and "| нові макети | 2 |" in text


def test_dev_has_no_new_layouts(evaluation):
    assert "| нові макети | 0 | немає даних |" in evaluation("dev")[0]


def test_extra_issues_are_visible_next_to_caught_defects(evaluation):
    text, files = evaluation("test")
    summary = json.loads(files["eval_baseline_test.json"].read_text())
    assert summary["defects_caught"] == [2, 2] and summary["defects_caught_exact"] == [1, 2]
    assert "без зайвих | 50.0% (1/2)" in text


def test_empty_split_is_a_clear_error(evaluation):
    with pytest.raises(ConfigError, match="«prod» немає документів"):
        evaluation("prod")


def test_model_name_gives_a_safe_file_name_and_no_cost(evaluation):
    text, files = evaluation("dev", name="ollama:hf.co/org/model:4b")
    assert set(files) == {"eval_ollama_hf.co_org_model_4b_dev.json", "eval_ollama_hf.co_org_model_4b_dev.md"}
    assert "| Вартість API | не використовується |" in text


def test_api_cost_is_shown(evaluation):
    text, files = evaluation("dev", name="claude:claude-opus-5-6")
    assert "eval_claude_claude-opus-5-6_dev.md" in files
    assert "| Вартість API | $0" in text
