"""One run: scan inbox -> read -> extract -> validate -> store -> deliver."""

from __future__ import annotations

import fcntl
import hashlib
import logging
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from tenacity import RetryCallState, Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from .config import Settings
from .crosscheck import crosscheck, garbled_letters
from .errors import ConfigError, PermanentError, ServiceDownError, TransientError
from .extractors import Extractor, build_extractor
from .reader import load
from .schema import Issue, IssueCode, Record, Status
from .sinks import Sink, build_sinks
from .store import Store
from .text import path_text
from .validate import validate

log = logging.getLogger(__name__)

SETTLE_SECONDS = 2  # a file younger than this may still be being copied
MAX_RETRY_AFTER = 60
TEMPORARY = {".tmp", ".part", ".partial", ".crdownload", ".download"}
SYSTEM_FILES = {"thumbs.db", "desktop.ini"}


class Pipeline:
    settle_seconds = SETTLE_SECONDS
    stop_at_first_outage = False

    def __init__(self, settings: Settings, extractor: Extractor | None = None, sinks: list[Sink] | None = None):
        self.settings = settings
        self.store = Store(settings.var / "state.db")
        self._extractor = extractor
        self._answered: set[str] = set()  # documents the model has reacted to, unlike files it never got
        self.sinks = build_sinks(settings) if sinks is None else sinks

    @property
    def extractor(self) -> Extractor:
        # Built lazily: reviewing documents must not require an API key.
        if self._extractor is None:
            self._extractor = build_extractor(self.settings)
        return self._extractor

    @contextmanager
    def lock(self, name: str) -> Iterator[None]:
        """One process at a time per state directory; the OS drops the lock if the process dies."""
        with open(self.settings.var / f"{name}.lock", "w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log.info("another docflow process is busy, waiting", extra={"lock": name})
                fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def run(self) -> Counter[str]:
        counts: Counter[str] = Counter()
        with self.lock("run"):
            try:
                self._process_inbox(counts)
            except ConfigError as e:
                counts.update(self._deliver())  # what is finished must not wait for the model to come back
                e.counts = dict(counts)
                raise
            counts.update(self._deliver())
        log.info("run finished", extra=dict(counts))
        return counts

    def _process_inbox(self, counts: Counter[str]) -> None:
        todo: dict[str, Path] = {}
        for path, doc_id in self._scan(counts):
            known = self.store.get(doc_id)
            if doc_id in todo or (known and known[0].status is not Status.FAILED):
                counts["skipped"] += 1
                log.debug("already processed", extra={"file": path.name, "doc_id": doc_id[:12]})
                continue
            todo[doc_id] = path

        with ThreadPoolExecutor(self.settings.workers) as pool:
            left = deque((path, doc_id, pool.submit(self.process_file, path, doc_id)) for doc_id, path in todo.items())
            try:
                # Saved in file-name order, so "which copy came first" does not depend on timing.
                held = None  # met a server error; the next one sent to the model tells whose fault it was
                while left:
                    path, doc_id, future = left[0]
                    try:
                        record = future.result()
                    except ServiceDownError as e:
                        if self.stop_at_first_outage or not e.maybe_document:
                            raise
                        if held:
                            names = f"{path_text(held[0].name)}, {path_text(path.name)}"
                            raise ServiceDownError(f"{e}. Зупинено на файлах: {names}", maybe_document=True) from e
                        held = path, doc_id, e
                        left.popleft()
                        continue
                    if held and doc_id in self._answered:
                        self._blame(*held, counts)
                        held = None
                    self._save(record, path, counts)
                    left.popleft()
                if held:  # nothing after it to compare with: it must not stay invisible
                    self._blame(*held, counts)
            except BaseException:  # Ctrl-C included: the rest of the queue would still be read, and billed
                pool.shutdown(cancel_futures=True)
                for path, _, future in left:  # these answers are already paid for
                    if not future.cancelled() and not future.exception():
                        self._save(future.result(), path, counts)
                raise

    def _blame(self, path: Path, doc_id: str, error: ServiceDownError, counts: Counter[str]) -> None:
        """The server fails on this document only: a failed attempt, so that a human sees it in the end."""
        record = Record(
            doc_id=doc_id, filename=path_text(path.name), status=Status.REVIEW, extractor=self.extractor.name
        )
        self._failed_attempt(record, error)
        self._save(record, path, counts)

    def _failed_attempt(self, record: Record, error: Exception) -> None:
        attempt = self.store.attempts(record.doc_id) + 1
        if attempt < self.settings.max_attempts:
            record.status = Status.FAILED
        record.issues = [_failure(f"{error} (спроба {attempt})")]
        log.warning("transient failure", extra={"file": record.filename, "error": str(error)})

    def _save(self, record: Record, path: Path, counts: Counter[str]) -> None:
        record = self.store.save(record, path, [s.name for s in self.sinks])
        counts[record.status.value] += 1
        log.info(
            "document processed",
            extra={
                "file": record.filename, "doc_id": record.doc_id[:12], "status": record.status.value,
                "issues": [i.code.value for i in record.issues],
                "seconds": record.seconds, "cost_usd": record.cost_usd,
            },
        )  # fmt: skip

    def _scan(self, counts: Counter[str] | None = None) -> list[tuple[Path, str]]:
        """Settled inbox files with their sha256; unchanged files are not read again."""
        self.settings.inbox.mkdir(parents=True, exist_ok=True)
        known = self.store.file_ids()
        result = []
        for path in sorted(self.settings.inbox.rglob("*")):
            if _ignored(path.relative_to(self.settings.inbox)) or not path.is_file():
                continue
            try:
                stat = path.stat()
                # A timestamp in the future (wrong clock, unpacked archive) counts as settled.
                if abs(time.time() - stat.st_mtime) < self.settle_seconds:
                    if counts is not None:
                        counts["settling"] += 1
                    continue
                # ctime cannot be set by hand, so replacing a file always changes the stamp.
                stamp = f"{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}"
                key = path_text(path.resolve())
                seen, doc_id = known.get(key, ("", ""))
                if seen != stamp:
                    with open(path, "rb") as f:
                        doc_id = hashlib.file_digest(f, "sha256").hexdigest()
                    self.store.remember_file(key, stamp, doc_id)
            except (OSError, ValueError) as e:  # removed a moment ago, no permission, an impossible name
                log.warning("cannot read file, will retry next run", extra={"file": path.name, "error": str(e)})
                continue
            result.append((path, doc_id))
        return result

    def process_file(self, path: Path, doc_id: str) -> Record:
        """Read, extract, validate. Raises only ConfigError; anything else becomes a status."""
        started = time.perf_counter()
        record = Record(
            doc_id=doc_id, filename=path_text(path.name), status=Status.REVIEW, extractor=self.extractor.name
        )
        record.cost_usd = 0.0  # an unreadable file is never sent to a model
        try:
            file = load(path, self.settings.models)
            record.cost_usd = None  # unknown from here on, unless the extractor tells
            try:
                extraction = self.extractor.extract(file)
            except (TransientError, PermanentError):
                self._answered.add(doc_id)
                raise
            self._answered.add(doc_id)
            record.document = extraction.document
            record.cost_usd = extraction.cost_usd
            record.issues = validate(extraction.document) + crosscheck(extraction.document, file)
            if not self.extractor.reads_images and file.confidence < self.settings.min_ocr_confidence:
                record.issues.append(
                    Issue(
                        code=IssueCode.LOW_OCR_CONFIDENCE,
                        message=f"Впевненість OCR {file.confidence:.2f}".replace(".", ","),
                    )
                )
            if not self.extractor.reads_images and garbled_letters(file):
                record.issues.append(
                    Issue(
                        code=IssueCode.SUSPECT_LETTERS,
                        message="У тексті майже немає літери «і»: її, ймовірно, прочитано як «и». Звірте назви",
                    )
                )
            record.status = Status.REVIEW if record.issues else Status.ACCEPTED
        except ConfigError:
            raise
        except TransientError as e:
            self._failed_attempt(record, e)
            if record.cost_usd is None:
                record.cost_usd = e.cost_usd
        except PermanentError as e:
            record.issues = [_failure(str(e))]
            if record.cost_usd is None:
                record.cost_usd = e.cost_usd
        except Exception as e:
            # One odd document must not stop the batch; a human sees it in the queue.
            log.exception("unexpected failure", extra={"file": path.name})
            record.issues = [_failure(f"Несподівана помилка: {type(e).__name__}: {e}")]
        record.seconds = round(time.perf_counter() - started, 2)
        return record

    def _deliver(self) -> Counter[str]:
        """Tables are read, changed and written back, so only one process may deliver at a time."""
        with self.lock("deliver"):
            return self._deliver_pending()

    def _deliver_pending(self) -> Counter[str]:
        counts: Counter[str] = Counter()
        for sink in self.sinks:
            pending = self.store.pending(sink.name)
            records = [record for record, _ in pending]
            try:
                if len(records) > 1 and hasattr(sink, "deliver_many"):
                    try:
                        _with_retries(sink.deliver_many, records)
                    except TransientError:
                        raise
                    except Exception as e:
                        # One bad record fails the whole batch: find it by going one by one.
                        log.warning("batch refused, delivering one by one", extra={"sink": sink.name, "error": str(e)})
                    else:
                        for record, version in pending:
                            self.store.mark(record.doc_id, version, sink.name, "sent")
                        counts["delivered"] += len(records)
                        continue
                for record, version in pending:
                    try:
                        _with_retries(sink.deliver, record)
                    except TransientError:
                        raise
                    except Exception as e:
                        log.error("delivery failed", extra={"sink": sink.name, "error": f"{type(e).__name__}: {e}"})
                        self.store.mark(record.doc_id, version, sink.name, "dead", str(e))
                        counts["delivery_failed"] += 1
                    else:
                        self.store.mark(record.doc_id, version, sink.name, "sent")
                        counts["delivered"] += 1
            except TransientError as e:
                # The service is down: keep the queue and stop hammering it.
                log.warning("sink unavailable, will retry next run", extra={"sink": sink.name, "error": str(e)})
                counts["delivery_postponed"] += 1
        return counts

    def redeliver(self, sinks: Iterable[str] | None = None) -> tuple[int, Counter[str]]:
        """Send failed deliveries again or, given sink names, the whole history to those sinks."""
        queued = self.store.requeue_dead() if sinks is None else self.store.requeue_all(sinks)
        return queued, self._deliver()

    def retry(self, doc_ids: Iterable[str]) -> list[str]:
        """Queue documents for the next run. Returns those whose file is no longer in the inbox."""
        present = {doc_id for _, doc_id in self._scan()}
        missing = []
        for doc_id in doc_ids:
            if doc_id in present:
                self.store.reset(doc_id)
            else:
                missing.append(doc_id)
        return missing

    def resolve(self, record: Record, path: Path, status: Status, force: bool = False) -> Record:
        """Store a human decision and pass it on to the sinks.

        A run going on at the same time is not waited for: the store notices who was first.
        """
        seen = record.status
        record = record.model_copy(update={"status": status, "approved": status is Status.ACCEPTED})
        record = self.store.save(record, path, [s.name for s in self.sinks], force, seen)
        self._deliver()
        return record


def _ignored(path: Path) -> bool:
    """Hidden, temporary and half-downloaded files, also inside such folders."""
    return path.name.lower() in SYSTEM_FILES or any(
        part.startswith((".", "~$")) or Path(part).suffix.lower() in TEMPORARY for part in path.parts
    )


def _with_retries(send: Callable, payload: Record | list[Record]) -> None:
    for attempt in Retrying(
        retry=retry_if_exception_type(TransientError), stop=stop_after_attempt(3), wait=_wait, reraise=True
    ):
        with attempt:
            send(payload)


def _failure(message: str) -> Issue:
    return Issue(code=IssueCode.EXTRACTION_FAILED, message=message)


_backoff = wait_exponential_jitter(initial=1, max=20)


def _wait(state: RetryCallState) -> float:
    error = state.outcome.exception() if state.outcome else None
    if isinstance(error, TransientError) and error.retry_after:
        return min(error.retry_after, MAX_RETRY_AFTER)
    return _backoff(state)
