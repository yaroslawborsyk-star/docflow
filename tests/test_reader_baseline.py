"""Real files through real OCR; needs the models that the first run downloads."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from docflow.errors import PermanentError
from docflow.extractors.baseline import BaselineExtractor, find_date, to_decimal
from docflow.reader import MAX_PAGES, MAX_PIXELS, load
from docflow.schema import Document

ROOT = Path(__file__).parent.parent
SAMPLES, MODELS = ROOT / "data/samples", ROOT / "models"
TRUTH = {t["file"]: t for t in json.loads((ROOT / "data/ground_truth.json").read_text())["documents"]}


@pytest.mark.parametrize("name", ["doc_003.pdf", "doc_011.pdf", "doc_016.pdf", "doc_021.pdf"])
def test_digital_layouts_are_exact(name):
    got = BaselineExtractor().extract(load(SAMPLES / name, MODELS)).document
    assert got == Document.model_validate(TRUTH[name]["expected"])


def assert_reads_like_doc_022(page):
    text = [" ".join(c.text for c in row) for row in page.rows]
    assert "ВИДАТКОВА" in " ".join(text[:9]) and "8326.14" in " ".join(text[-6:])


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_turned_scan_reads_like_the_upright_one(tmp_path, angle):
    with Image.open(SAMPLES / "doc_022.jpg") as image:
        image.rotate(angle, expand=True).save(tmp_path / "turned.png")
    assert_reads_like_doc_022(load(tmp_path / "turned.png", MODELS).pages[0])


def test_every_tiff_frame_is_a_page(tmp_path):
    with Image.open(SAMPLES / "doc_022.jpg") as first, Image.open(SAMPLES / "doc_006.png") as second:
        first.save(tmp_path / "scan.tiff", save_all=True, append_images=[second])
    pages = load(tmp_path / "scan.tiff", MODELS).pages
    assert len(pages) == 2 and len(pages[1].rows) > 10
    assert_reads_like_doc_022(pages[0])


def test_extra_frames_of_a_photo_are_not_pages(tmp_path):
    with Image.open(SAMPLES / "doc_022.jpg") as image:  # phones store a preview or a depth map this way
        image.save(tmp_path / "photo.jpg", format="MPO", save_all=True, append_images=[image.resize((90, 120))])
    assert len(load(tmp_path / "photo.jpg", MODELS).pages) == 1


def test_iphone_photo_with_exif_rotation(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # "turn 90 degrees clockwise to view"
    with Image.open(SAMPLES / "doc_022.jpg") as image:
        size = image.size
        image.rotate(90, expand=True).save(tmp_path / "IMG_0001.HEIC", exif=exif, quality=90)
    page = load(tmp_path / "IMG_0001.HEIC", MODELS).pages[0]
    assert page.image.size == size
    assert_reads_like_doc_022(page)


def scan_with_text_layer(path, lines):
    canvas = Canvas(str(path), pagesize=(595, 842))
    canvas.drawImage(str(SAMPLES / "doc_022.jpg"), 0, 0, 595, 842)
    for i, line in enumerate(lines):
        canvas.drawString(20, 20 + 12 * i, line)
    canvas.save()
    return load(path, MODELS).pages[0]


def test_signature_stamp_does_not_hide_a_scan(tmp_path):
    stamp = "Signed with a qualified electronic signature 14.10.2026"
    page = scan_with_text_layer(tmp_path / "signed.pdf", [stamp])
    assert page.source == "ocr"
    assert_reads_like_doc_022(page)
    searchable = scan_with_text_layer(tmp_path / "searchable.pdf", [f"{i} {stamp}" for i in range(40)])
    assert searchable.source == "text" and len(searchable.rows) == 40  # made by a scanner: no need to read it again


def test_huge_page_is_not_rendered_at_full_size(tmp_path):
    canvas = Canvas(str(tmp_path / "huge.pdf"), pagesize=(7200, 7200))
    canvas.drawString(100, 100, "A text layer that is long enough to need no OCR")
    canvas.save()
    image = load(tmp_path / "huge.pdf", MODELS).pages[0].image
    assert image.width * image.height <= MAX_PIXELS * 1.01


def test_broken_and_unknown_files(tmp_path):
    for name, message in (
        ("broken.pdf", "не вдалося відкрити"), ("broken.png", "не вдалося відкрити"),
        ("broken.heic", "не вдалося відкрити"), ("notes.docx", "непідтримуваний тип"),
    ):  # fmt: skip
        (tmp_path / name).write_bytes(b"not a document")
        with pytest.raises(PermanentError, match=message):
            load(tmp_path / name, MODELS)


def test_truncated_tiff_is_reported_as_damaged(tmp_path):
    page = Image.new("RGB", (400, 400), "white")
    page.save(tmp_path / "whole.tif", save_all=True, append_images=[page])
    whole = (tmp_path / "whole.tif").read_bytes()
    (tmp_path / "cut.tif").write_bytes(whole[: len(whole) // 3])
    with pytest.raises(PermanentError, match="не вдалося відкрити"):
        load(tmp_path / "cut.tif", MODELS)


@pytest.mark.parametrize("name", ["long.tif", "long.pdf"])
def test_too_many_pages(tmp_path, name):
    pages = [Image.new("L", (20, 20), "white")] * (MAX_PAGES + 1)
    pages[0].save(tmp_path / name, save_all=True, append_images=pages[1:])
    with pytest.raises(PermanentError, match=f"забагато сторінок: {MAX_PAGES + 1}"):
        load(tmp_path / name, MODELS)


@pytest.mark.parametrize(
    ("text", "value"),
    [("1 234,50", "1234.50"), ("1'234,50", "1234.50"), ("1234.50", "1234.50"), ("1.234,50", "1234.50"), ("7", "7")],
)
def test_number_formats(text, value):
    assert to_decimal(text) == Decimal(value)


@pytest.mark.parametrize("text", ["від 3 жовтня 2026 р.", "03.10.2026", "Дата: 03/10/26"])
def test_dates_are_day_first(text):
    assert find_date(text) == date(2026, 10, 3)
