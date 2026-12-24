"""File -> upright page images + text with layout. OCR runs only where there is no text layer."""

from __future__ import annotations

import logging
import math
import statistics
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageOps, ImageSequence
from pillow_heif import register_heif_opener

from .errors import PermanentError

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".heic", ".heif"}
MAX_PAGES = 20
RENDER_DPI = 200
MAX_PIXELS = 20_000_000  # per rendered page; A4 takes 4 million, a hostile 7200 pt page would take 400
MIN_TEXT_CHARS = 40  # below this a "text layer" is just scanner metadata
SCAN_SHARE = 0.7  # an image over this share of the page is a scan or a background

register_heif_opener()  # iPhone photos

log = logging.getLogger(__name__)
_lock = threading.Lock()  # neither pdfium nor the OCR wrapper is thread-safe


@dataclass(frozen=True)
class Cell:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    score: float = 1.0

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Page:
    image: Image.Image
    rows: list[list[Cell]]
    source: str  # "text" | "ocr"


@dataclass
class LoadedFile:
    pages: list[Page] = field(default_factory=list)
    path: Path | None = None

    @property
    def text(self) -> str:
        return "\n\n".join(
            "\n".join("   ".join(c.text for c in row) for row in page.rows) for page in self.pages
        )

    @property
    def confidence(self) -> float:
        """Length-weighted OCR confidence; 1.0 when every page had a text layer."""
        cells = [c for p in self.pages for r in p.rows for c in r]
        weight = sum(len(c.text) for c in cells)
        return sum(c.score * len(c.text) for c in cells) / weight if weight else 0.0


def load(path: Path, models_dir: Path) -> LoadedFile:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise PermanentError(f"непідтримуваний тип файлу «{path.suffix}»")
    with _lock:
        try:
            pages = _read_pdf(path) if suffix == ".pdf" else _read_image(path)
        except PermanentError:
            raise
        except Exception as e:  # on damaged files Pillow raises anything, even TypeError
            log.warning("cannot open file", extra={"file": path.name, "error": str(e)})
            raise PermanentError("не вдалося відкрити файл: він пошкоджений або захищений паролем") from e
        return LoadedFile([page if page.source == "text" else _read(page, models_dir) for page in pages], path)


def _check_page_count(count: int) -> None:
    if count > MAX_PAGES:
        raise PermanentError(f"забагато сторінок: {count}, дозволено не більше {MAX_PAGES}")


def _read_image(path: Path) -> list[Page]:
    with Image.open(path) as img:
        # Only TIFF frames are pages. A phone JPEG may carry extra frames too: previews, depth maps.
        frames = ImageSequence.Iterator(img) if img.format == "TIFF" else [img]
        if img.format == "TIFF":
            _check_page_count(img.n_frames)
        return [Page(ImageOps.exif_transpose(frame).convert("RGB"), [], "ocr") for frame in frames]


def _read_pdf(path: Path) -> list[Page]:
    """Pages without a usable text layer come back with the source "ocr" and go to OCR."""
    pages = []
    with pdfium.PdfDocument(path) as pdf:
        _check_page_count(len(pdf))
        for page in pdf:
            width, height = page.get_size()
            scale = min(RENDER_DPI / 72, math.sqrt(MAX_PIXELS / (width * height)))
            image = page.render(scale=scale).to_pil().convert("RGB")
            cells = _text_layer(page)
            if sum(len(c.text) for c in cells) >= MIN_TEXT_CHARS:
                # An e-signature stamp on a scan is a text layer too, so OCR has to confirm it.
                pages.append(Page(image, group_rows(cells), "ocr" if _is_scan(page) else "text"))
            else:
                pages.append(Page(image, [], "ocr"))
    return pages


def _is_scan(page: pdfium.PdfPage) -> bool:
    width, height = page.get_size()
    for image in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]):
        left, bottom, right, top = image.get_bounds()
        shown = max(0, min(right, width) - max(left, 0)) * max(0, min(top, height) - max(bottom, 0))
        if shown >= SCAN_SHARE * width * height:
            return True
    return False


def _read(page: Page, models_dir: Path) -> Page:
    """OCR, unless a scan has a text layer that says as much: then the layer is better."""
    read = _ocr(page.image, models_dir)
    if page.rows and _length(page) >= _length(read) / 2:
        return Page(page.image, page.rows, "text")
    return read


def _length(page: Page) -> int:
    return sum(len(c.text) for row in page.rows for c in row)


def _text_layer(page: pdfium.PdfPage) -> list[Cell]:
    height = page.get_height()
    textpage = page.get_textpage()
    cells = []
    for i in range(textpage.count_rects()):
        left, bottom, right, top = textpage.get_rect(i)
        text = " ".join(textpage.get_text_bounded(left, bottom, right, top).split())
        if text:
            cells.append(Cell(left, height - top, right, height - bottom, text))
    return cells


@lru_cache(maxsize=1)
def _engine(models_dir: Path):
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    class Engine(RapidOCR):
        """Remembers which lines the classifier had to flip, to spot upside-down pages."""

        flips: list[bool] = []

        def get_rotated_180_flags(self, cls_res):
            self.flips = super().get_rotated_180_flags(cls_res) or []
            return self.flips

    models_dir.mkdir(parents=True, exist_ok=True)
    return Engine(
        params={
            "Global.model_root_dir": str(models_dir),
            "Global.log_level": "warning",
            "Rec.lang_type": LangRec.ESLAV,  # Ukrainian, incl. і ї є ґ
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
    )


def _ocr(image: Image.Image, models_dir: Path) -> Page:
    engine = _engine(models_dir)
    result = engine(np.asarray(image)[:, :, ::-1])  # the engine expects BGR
    if _is_sideways(result.boxes):
        log.info("page is sideways, rotating")
        image = image.rotate(90, expand=True)  # if this is the wrong way, the check below fixes it
        result = engine(np.asarray(image)[:, :, ::-1])
    if engine.flips and sum(engine.flips) > len(engine.flips) / 2:
        log.info("page is upside down, rotating")
        image = image.rotate(180)
        result = engine(np.asarray(image)[:, :, ::-1])
    if result.boxes is None:
        return Page(image, [], "ocr")

    # Undo skew on coordinates only, otherwise one table row smears over several lines.
    boxes = [np.asarray(b, dtype=float) for b in result.boxes]
    angles = [
        math.atan2(b[1][1] - b[0][1], b[1][0] - b[0][0])
        for b in boxes
        if b[1][0] - b[0][0] > 60
    ]
    angle = statistics.median(angles) if angles else 0.0
    rotation = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    cells = []
    for box, text, score in zip(boxes, result.txts, result.scores):
        pts = box @ rotation.T
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        cells.append(Cell(x0, y0, x1, y1, " ".join(text.split()), float(score)))
    return Page(image, group_rows(cells), "ocr")


def _is_sideways(boxes: np.ndarray | None) -> bool:
    """Lines of text are wide; on a page turned by 90 degrees most boxes are tall."""
    if boxes is None:
        return False
    sizes = [np.ptp(np.asarray(b), axis=0) for b in boxes]
    return sum(h > w for w, h in sizes) > len(sizes) / 2


def group_rows(cells: list[Cell]) -> list[list[Cell]]:
    """Cluster cells into visual rows: same row if centres differ by under half a line height."""
    rows: list[list[Cell]] = []
    for cell in sorted(cells, key=lambda c: c.yc):
        if rows:
            row = rows[-1]
            centre = sum(c.yc for c in row) / len(row)
            height = min(cell.y1 - cell.y0, statistics.median(c.y1 - c.y0 for c in row))
            if abs(cell.yc - centre) < height * 0.5:
                row.append(cell)
                continue
        rows.append([cell])
    return [sorted(row, key=lambda c: c.x0) for row in rows]
