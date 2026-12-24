import json
import logging
import sys
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .text import printable

_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            **{k: v for k, v in vars(record).items() if k not in _STANDARD},
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        extra = " ".join(f"{k}={v}" for k, v in vars(record).items() if k not in _STANDARD and v not in (None, []))
        return printable(f"{record.levelname:<7} {record.getMessage()}  {extra}".rstrip())


def setup_logging(var: Path) -> None:
    (var / "logs").mkdir(parents=True, exist_ok=True)
    file = RotatingFileHandler(
        var / "logs" / "docflow.jsonl", maxBytes=5_000_000, backupCount=3, encoding="utf-8", errors="backslashreplace"
    )
    file.setFormatter(JsonFormatter())
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(ConsoleFormatter())
    logger = logging.getLogger("docflow")
    for old in logger.handlers:  # called again by every scheduled run
        old.close()
    logger.setLevel(logging.INFO)
    logger.handlers = [file, console]
    logger.propagate = False
