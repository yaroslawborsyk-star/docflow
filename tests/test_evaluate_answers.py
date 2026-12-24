"""Saved answers made from the dev truth must score 100%; an unusable answer must cost its document."""

import json
import runpy
from pathlib import Path

import pytest

from docflow import pipeline
from docflow.reader import Cell, LoadedFile, Page

ROOT = Path(__file__).parent.parent
main = runpy.run_path(str(ROOT / "scripts/evaluate_answers.py"))["main"]
DEV = [t for t in json.loads((ROOT / "data/ground_truth.json").read_text())["documents"] if t["split"] == "dev"]


@pytest.fixture
def answers(tmp_path, monkeypatch):
    page = Page(None, [[Cell(0, 0, 1, 1, "text")]], "text")
    monkeypatch.setattr(pipeline, "load", lambda path, _: LoadedFile([page], path))
    monkeypatch.setattr(pipeline, "crosscheck", lambda *_: [])  # the stub text has no values to compare with
    (tmp_path / "data").symlink_to(ROOT / "data")
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "answers"
    folder.mkdir()
    for t in DEV:
        (folder / t["file"]).with_suffix(".json").write_text(json.dumps(t["expected"]))
    return folder


def report(folder):
    main([str(folder), "claude-code", "dev"])
    stem = folder.parent / "reports/eval_claude-code_dev"
    return json.loads(stem.with_suffix(".json").read_text()), stem.with_suffix(".md").read_text()


def test_perfect_answers_score_100(answers):
    summary, text = report(answers)
    ok, n = summary["field_accuracy"]
    assert ok == n > 300
    assert summary["perfect_documents"] == [10, 10] and summary["defects_caught"] == [4, 4]
    assert summary["median_seconds"] is summary["max_seconds"] is summary["cost_usd"] is None
    assert text.splitlines()[2].startswith("Читання через Claude Code, не через API")
    assert text.count("не вимірювалось") == 2


def test_missing_and_invalid_answers_count_as_wrong(answers, capsys):
    (answers / "doc_003.json").unlink()
    (answers / "doc_011.json").write_text('{"number": "1"}')
    summary, _ = report(answers)
    assert summary["documents"] == 10 and summary["perfect_documents"] == [8, 10]
    ok, n = summary["field_accuracy"]
    assert n > 300 and ok < n - 20
    assert "Без придатної відповіді: 2" in capsys.readouterr().out
