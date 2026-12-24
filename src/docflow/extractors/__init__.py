import base64
import io
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from ..config import Settings
from ..reader import LoadedFile
from ..schema import Document


@dataclass
class Extraction:
    document: Document
    cost_usd: float | None = 0.0  # None = unknown


class Extractor(Protocol):
    name: str
    reads_images: bool  # False: OCR text is the only input, so its quality is critical

    def extract(self, file: LoadedFile) -> Extraction: ...


def jpeg_base64(image: Image.Image, max_side: int) -> str:
    image = image.copy()
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return base64.standard_b64encode(buffer.getvalue()).decode()


def build_extractor(settings: Settings) -> Extractor:
    if settings.extractor == "claude":
        from .claude import ClaudeExtractor

        return ClaudeExtractor(settings)
    if settings.extractor == "ollama":
        from .ollama import OllamaExtractor

        return OllamaExtractor(settings)
    from .baseline import BaselineExtractor

    return BaselineExtractor()
