import os
import time
from datetime import date

import pytest

from docflow.config import Settings
from docflow.extractors import Extraction
from docflow.reader import Cell, LoadedFile, Page
from docflow.schema import Document


def make_document(**changes) -> Document:
    data = {
        "doc_type": "invoice", "number": "СФ-0001", "issue_date": date(2026, 10, 14),
        "due_date": date(2026, 10, 28), "supplier_name": "ТОВ «Тестова Мрія»", "supplier_code": "99000011",
        "supplier_iban": "UA213223130000026007233566001", "buyer_name": "ФОП Вигадана О. І.",
        "buyer_code": "99000040", "currency": "UAH",
        "items": [
            {"name": "Папір А4", "unit": "пачка", "quantity": 3, "unit_price": 185.5, "amount": 556.5},
            {"name": "Ручка", "unit": "шт", "quantity": 10, "unit_price": 4.35, "amount": 43.5},
        ],
        "subtotal": 600, "vat_rate": 20, "vat_amount": 120, "total": 720,
    }  # fmt: skip
    return Document.model_validate({**data, **changes})


class FakeExtractor:
    """Answers with queued results; the last one repeats."""

    name = "fake"
    reads_images = True

    def __init__(self, *results):
        self.results = list(results)
        self.calls = 0

    def extract(self, file):
        self.calls += 1
        result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(result, Exception):
            raise result
        return Extraction(result)


class MemorySink:
    name = "memory"

    def __init__(self, *errors):
        self.errors = list(errors)
        self.delivered = []

    def deliver(self, record):
        if self.errors:
            raise self.errors.pop(0)
        self.delivered.append(record)


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None, DOCFLOW_INBOX=tmp_path / "inbox", DOCFLOW_VAR=tmp_path / "var", DOCFLOW_WORKERS=2
    )


@pytest.fixture
def drop(settings, monkeypatch):
    """Put a file in the inbox. Reading is stubbed: these tests are about the pipeline."""
    cell = Cell(0, 0, 10, 10, "text", 0.99)
    monkeypatch.setattr("docflow.pipeline.load", lambda *_: LoadedFile([Page(None, [[cell]], "ocr")]))
    monkeypatch.setattr("docflow.pipeline.crosscheck", lambda *_: [])  # the stub text has no values to compare with

    def _drop(name: str, content: bytes | None = None):
        settings.inbox.mkdir(parents=True, exist_ok=True)
        path = settings.inbox / name
        path.write_bytes(content or name.encode())
        old = time.time() - 60
        os.utime(path, (old, old))
        return path

    return _drop


