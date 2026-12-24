"""SQLite state: what has been processed, and an outbox of what still has to be delivered."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from .errors import ReviewError
from .schema import Issue, IssueCode, Record, Status
from .text import path_text
from .validate import buyer_key, dedup_key, similar_key

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY, path TEXT NOT NULL, status TEXT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0, dedup_key TEXT, record TEXT NOT NULL,
  updated_at TEXT NOT NULL, similar_key TEXT, buyer_key TEXT
);
CREATE INDEX IF NOT EXISTS documents_dedup ON documents(dedup_key);
CREATE TABLE IF NOT EXISTS outbox (
  doc_id TEXT NOT NULL, sink TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
  attempts INTEGER NOT NULL DEFAULT 0, error TEXT,
  PRIMARY KEY (doc_id, sink)
);
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, stamp TEXT NOT NULL, doc_id TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.RLock()
        self._migrate()

    def _migrate(self) -> None:
        """state.db made before a duplicate key existed gets the column, filled in for old documents."""
        with self._tx() as db:
            columns = [c["name"] for c in db.execute("PRAGMA table_info(documents)")]
            for name, key in (("similar_key", similar_key), ("buyer_key", buyer_key)):
                if name not in columns:
                    db.execute(f"ALTER TABLE documents ADD COLUMN {name} TEXT")
                    for row in db.execute("SELECT doc_id, record FROM documents").fetchall():
                        document = Record.model_validate_json(row["record"]).document
                        if document:
                            db.execute(
                                f"UPDATE documents SET {name} = ? WHERE doc_id = ?", (key(document), row["doc_id"])
                            )
            db.execute("CREATE INDEX IF NOT EXISTS documents_similar ON documents(similar_key)")
            db.execute("CREATE INDEX IF NOT EXISTS documents_buyer ON documents(buyer_key)")

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _tx(self):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _query(self, sql: str, args: Iterable = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, tuple(args)).fetchall()

    def get(self, id_prefix: str) -> tuple[Record, Path] | None:
        rows = self._query(
            "SELECT record, path FROM documents WHERE substr(doc_id, 1, ?) = ? LIMIT 2",
            (len(id_prefix), id_prefix),
        )
        if len(rows) != 1:
            return None
        return Record.model_validate_json(rows[0]["record"]), Path(rows[0]["path"])

    def attempts(self, doc_id: str) -> int:
        rows = self._query("SELECT attempts FROM documents WHERE doc_id = ?", (doc_id,))
        return rows[0]["attempts"] if rows else 0

    def records(self, status: Status | None = None) -> list[Record]:
        where, args = ("WHERE status = ?", (status,)) if status else ("", ())
        rows = self._query(f"SELECT record FROM documents {where} ORDER BY updated_at, doc_id", args)
        return [Record.model_validate_json(r["record"]) for r in rows]

    def save(
        self, record: Record, path: Path, sinks: Iterable[str], force: bool = False, seen: Status | None = None
    ) -> Record:
        """Store the result and queue deliveries in one transaction.

        `seen` marks a human decision: the status the human was looking at. People decide while a run
        is going on, so both sides check here that the other has not been faster.

        The duplicate check lives here because it must be atomic with the insert.
        A copy goes to review; accepting a copy by hand raises ReviewError unless forced.
        """
        keys = {
            name: key(record.document) if record.document else None
            for name, key in (("dedup_key", dedup_key), ("similar_key", similar_key), ("buyer_key", buyer_key))
        }
        with self._tx() as db:
            current = db.execute("SELECT status, record FROM documents WHERE doc_id = ?", (record.doc_id,)).fetchone()
            if seen and (not current or current["status"] != seen):
                raise ReviewError("Документ уже опрацьовано")
            if not seen and current and current["status"] != Status.FAILED:
                return Record.model_validate_json(current["record"])
            # Rejecting and reopening say nothing about being a copy.
            settled = record.status is Status.REJECTED or seen in (Status.ACCEPTED, Status.REJECTED)
            issue = None if settled else _duplicate(db, record, keys)
            if issue and record.approved and not force:
                raise ReviewError(f"{issue.message}\nПрийняти все одно: --force")
            if issue:
                record = record.model_copy(
                    update={
                        "status": record.status if record.approved else Status.REVIEW,
                        "issues": [*record.issues, issue],
                    }
                )
            db.execute(
                """INSERT INTO documents
                     (doc_id, path, status, attempts, dedup_key, similar_key, buyer_key, record, updated_at)
                   VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?)
                   ON CONFLICT(doc_id) DO UPDATE SET status = excluded.status,
                     attempts = attempts + 1, path = excluded.path, dedup_key = excluded.dedup_key,
                     similar_key = excluded.similar_key, buyer_key = excluded.buyer_key,
                     record = excluded.record, updated_at = excluded.updated_at""",
                (
                    record.doc_id, path_text(path.resolve()), record.status, *keys.values(),
                    record.model_dump_json(), datetime.now(UTC).isoformat(),
                ),
            )  # fmt: skip
            if record.status is not Status.FAILED:
                db.executemany(
                    """INSERT INTO outbox (doc_id, sink) VALUES (?, ?)
                       ON CONFLICT DO UPDATE SET state = 'pending', attempts = 0, error = NULL""",
                    [(record.doc_id, sink) for sink in sinks],
                )
        return record

    def pending(self, sink: str) -> list[tuple[Record, str]]:
        """Records to deliver, each with its version for `mark`."""
        rows = self._query(
            """SELECT record, updated_at FROM outbox JOIN documents USING (doc_id)
               WHERE sink = ? AND state = 'pending' AND status != 'failed' ORDER BY updated_at, doc_id""",
            (sink,),
        )
        return [(Record.model_validate_json(r["record"]), r["updated_at"]) for r in rows]

    def mark(self, doc_id: str, version: str, sink: str, state: str, error: str | None = None) -> None:
        """A document changed during its delivery stays in the queue: the new version was not sent."""
        with self._tx() as db:
            db.execute(
                """UPDATE outbox SET state = ?, error = ?, attempts = attempts + 1 WHERE doc_id = ? AND sink = ?
                   AND EXISTS (SELECT 1 FROM documents WHERE doc_id = outbox.doc_id AND updated_at = ?)""",
                (state, error, doc_id, sink, version),
            )

    def requeue_dead(self) -> int:
        with self._tx() as db:
            return db.execute("UPDATE outbox SET state = 'pending' WHERE state = 'dead'").rowcount

    def requeue_all(self, sinks: Iterable[str]) -> int:
        """Queue every document with a result again, including for sinks that never saw it."""
        with self._tx() as db:
            for sink in sinks:
                db.execute(
                    """INSERT INTO outbox (doc_id, sink) SELECT doc_id, ? FROM documents WHERE status != 'failed'
                       ON CONFLICT DO UPDATE SET state = 'pending', attempts = 0, error = NULL""",
                    (sink,),
                )
            return db.execute("SELECT count(*) FROM documents WHERE status != 'failed'").fetchone()[0]

    def undelivered(self, doc_id: str) -> list[tuple[str, str, str]]:
        rows = self._query(
            "SELECT sink, state, error FROM outbox WHERE doc_id = ? AND state != 'sent' ORDER BY sink", (doc_id,)
        )
        return [(r["sink"], r["state"], r["error"] or "") for r in rows]

    def reset(self, doc_id: str) -> None:
        """Give a document in review a fresh set of attempts, starting with the next run."""
        with self._tx() as db:
            db.execute(
                """UPDATE documents SET status = 'failed', attempts = 0,
                     record = json_set(record, '$.status', 'failed')
                   WHERE doc_id = ? AND status IN ('review', 'failed')""",
                (doc_id,),
            )

    def file_ids(self) -> dict[str, tuple[str, str]]:
        """path -> (stamp, doc_id): spares re-reading files that have not changed."""
        return {r["path"]: (r["stamp"], r["doc_id"]) for r in self._query("SELECT * FROM files")}

    def remember_file(self, path: str, stamp: str, doc_id: str) -> None:
        with self._tx() as db:
            db.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?)", (path, stamp, doc_id))

    def outbox_counts(self) -> list[tuple[str, str, int]]:
        rows = self._query("SELECT sink, state, count(*) n FROM outbox GROUP BY 1, 2 ORDER BY 1, 2")
        return [(r["sink"], r["state"], r["n"]) for r in rows]


def _duplicate(db: sqlite3.Connection, record: Record, keys: dict[str, str | None]) -> Issue | None:
    # Accepting by hand: the first of several unaccepted copies is the original, not a duplicate.
    # The rowid survives updates, so it tells which document came first.
    earlier = "AND (status = 'accepted' OR rowid < (SELECT rowid FROM documents WHERE doc_id = :id))"
    for column, value in keys.items():
        twin = value and db.execute(
            f"""SELECT record FROM documents WHERE {column} = :value AND doc_id != :id
                AND status IN ('accepted', 'review') {earlier if record.approved else ""}
                ORDER BY rowid LIMIT 1""",
            {"value": value, "id": record.doc_id},
        ).fetchone()
        if twin:
            name = Record.model_validate_json(twin["record"]).filename
            message = f"Такий документ уже є: {name}"
            if column == "similar_key":
                message = f"Можливий дублікат {name}: той самий постачальник, дата й сума, але інший номер"
            if column == "buyer_key":
                message = f"Можливий дублікат {name}: ті самі покупець, номер, дата й сума, але інший постачальник"
            return Issue(code=IssueCode.DUPLICATE, field="number", message=message)
    return None
