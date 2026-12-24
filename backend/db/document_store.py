"""SQLite storage for source chunks and publication recovery markers."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from backend.db.presentation_keywords import PresentationKeywords
from backend.db.slide_keywords import VISIBLE_PASSAGE
from backend.retrieval.pdf_keywords import PDFKeywords
from backend.schemas import Chunk


_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id  TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    modality  TEXT NOT NULL,
    text      TEXT NOT NULL,
    metadata  TEXT NOT NULL DEFAULT '{}'
);
"""

_CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_source_id ON chunks (source_id);
"""

_CREATE_TRANSACTIONS = """
CREATE TABLE IF NOT EXISTS storage_transactions (
    transaction_id TEXT PRIMARY KEY,
    committed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

_CREATE_WORKSPACE = """
CREATE TABLE IF NOT EXISTS local_workspace (
    slot INTEGER PRIMARY KEY CHECK (slot = 1),
    workspace_id TEXT NOT NULL
);
"""

_INSERT = (
    "INSERT OR REPLACE INTO chunks "
    "(chunk_id, source_id, modality, text, metadata) "
    "VALUES (?, ?, ?, ?, ?);"
)


def _row_to_chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        id=row["chunk_id"],
        source_id=row["source_id"],
        modality=row["modality"],
        text=row["text"],
        metadata=json.loads(row["metadata"]),
    )


def _chunk_to_row(chunk: Chunk) -> tuple:
    return (
        chunk.id,
        chunk.source_id,
        chunk.modality,
        chunk.text,
        json.dumps(chunk.metadata),
    )


class DocumentStore:
    """
    Thin SQLite wrapper for storing and retrieving Chunk objects.

    The database file is created automatically on first use.
    All writes use INSERT OR REPLACE so re-ingesting a source is safe.
    The connection is shared across threads, so every operation is
    serialised by a per-connection RLock.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._presentation_keywords: PresentationKeywords | None = None
        self._pdf_keywords = PDFKeywords()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")  # safe concurrent reads
        self._conn.execute("PRAGMA synchronous=FULL;")
        self._conn.executescript(_CREATE_TABLE + _CREATE_INDEX + _CREATE_TRANSACTIONS + _CREATE_WORKSPACE)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def save_chunks(self, chunks: list[Chunk]) -> None:
        """
        Persist a list of Chunks. Upserts on chunk_id — calling this again
        with the same chunks after re-ingestion will overwrite, not duplicate.
        Does not remove stale chunks; use replace_sources() for re-ingestion.
        """
        rows = [_chunk_to_row(chunk) for chunk in chunks]
        with self._lock:
            with self._conn:
                self._conn.executemany(_INSERT, rows)
            self._clear_keywords()

    @contextmanager
    def _publication_transaction(self, transaction_id: str | None) -> Iterator[None]:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE;")
                yield
                if transaction_id is not None:
                    self._conn.execute("INSERT INTO storage_transactions (transaction_id) VALUES (?);", (transaction_id,))
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
            self._clear_keywords()

    def replace_sources(
        self, chunks: list[Chunk], *, replaced_source_ids: Iterable[str] = (), transaction_id: str | None = None,
        workspace_id: str | None = None,
    ) -> list[str]:
        """
        Atomically replace every source present in *chunks*: all prior chunks
        of those source_ids are deleted and the new chunks inserted in one
        transaction. On any error nothing changes.

        Returns the chunk IDs that existed for the replaced sources before
        the call (callers use them to clean graph evidence references).
        """
        source_ids = list(dict.fromkeys([*(c.source_id for c in chunks), *replaced_source_ids]))
        rows = [_chunk_to_row(chunk) for chunk in chunks]
        with self._publication_transaction(transaction_id):
            old_ids: list[str] = []
            for sid in source_ids:
                old_ids.extend(
                    row[0] for row in self._conn.execute(
                        "SELECT chunk_id FROM chunks WHERE source_id = ?;", (sid,)
                    )
                )
                self._conn.execute("DELETE FROM chunks WHERE source_id = ?;", (sid,))
            self._conn.executemany(_INSERT, rows)
            if workspace_id is not None:
                self._conn.execute("INSERT OR REPLACE INTO local_workspace VALUES (1, ?)", (workspace_id,))
        return old_ids

    def workspace_id(self) -> str | None:
        """Persistent owner of the self-hosted data, absent on legacy installations."""
        with self._lock:
            row = self._conn.execute("SELECT workspace_id FROM local_workspace WHERE slot = 1").fetchone()
            return row[0] if row is not None else None

    def claim_workspace(self, workspace_id: str) -> None:
        """Bind a legacy store to the first browser that backs up its contents."""
        with self._lock, self._conn:
            self._conn.execute("INSERT OR IGNORE INTO local_workspace VALUES (1, ?)", (workspace_id,))

    def clear_all(self, *, transaction_id: str | None = None) -> int:
        """Delete every chunk in the store. Returns the number of rows deleted."""
        with self._publication_transaction(transaction_id):
            return self._conn.execute("DELETE FROM chunks;").rowcount

    @property
    def path(self) -> Path:
        return self._path

    def transaction_committed(self, transaction_id: str) -> bool:
        """The marker is committed atomically with the corresponding chunk update."""
        with self._lock:
            return self._conn.execute(
                "SELECT 1 FROM storage_transactions WHERE transaction_id = ?;", (transaction_id,)
            ).fetchone() is not None

    def forget_transaction(self, transaction_id: str) -> None:
        """Only safe after the associated journal has been durably removed."""
        with self._lock:
            self._conn.execute("DELETE FROM storage_transactions WHERE transaction_id = ?;", (transaction_id,))
            self._conn.commit()

    def prune_orphaned_transactions(self) -> int:
        """Remove markers only after the recovery manager resolved every journal.

        The single-writer mutation lock must exclude an active publication.
        Avoid an unnecessary commit when there are no orphaned markers.
        """
        with self._lock:
            count = self._conn.execute("SELECT COUNT(*) FROM storage_transactions;").fetchone()[0]
            if not count:
                return 0
            try:
                self._conn.execute("DELETE FROM storage_transactions;")
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
            return count

    def delete_source(self, source_id: str) -> int:
        """
        Remove all chunks belonging to source_id.
        Returns the number of rows deleted.
        Useful for cleanly re-ingesting a document.
        """
        with self._lock:
            with self._conn:
                cur = self._conn.execute(
                    "DELETE FROM chunks WHERE source_id = ?;", (source_id,)
                )
            self._clear_keywords()
            return cur.rowcount

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        """Return the Chunk with the given id, or None if not found."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?;", (chunk_id,)
            ).fetchone()
        return _row_to_chunk(row) if row else None

    def get_chunks_by_ids(self, chunk_ids: Iterable[str]) -> list[Chunk]:
        """Fetch distinct IDs in their requested order, omitting missing chunks.

        Bound each IN clause below SQLite's portable parameter limit rather
        than issuing a query for every graph node or vector search hit.
        """
        ids = list(dict.fromkeys(chunk_ids))
        rows_by_id: dict[str, sqlite3.Row] = {}
        with self._lock:
            for offset in range(0, len(ids), 400):
                batch = ids[offset:offset + 400]
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders});", batch
                ).fetchall()
                rows_by_id.update((row["chunk_id"], row) for row in rows)
        return [_row_to_chunk(rows_by_id[cid]) for cid in ids if cid in rows_by_id]

    def get_chunk_sources(self, chunk_ids: Iterable[str]) -> dict[str, str]:
        """Map distinct existing chunk IDs to their stored source_id, in request order.

        Reads only the two metadata columns in bounded IN batches, so grouping
        graph nodes by document never loads passage text. Empty input runs no SQL.
        """
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return {}
        sources: dict[str, str] = {}
        with self._lock:
            for offset in range(0, len(ids), 400):
                batch = ids[offset:offset + 400]
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT chunk_id, source_id FROM chunks WHERE chunk_id IN ({placeholders});", batch
                ).fetchall()
                sources.update((row["chunk_id"], row["source_id"]) for row in rows)
        return {cid: sources[cid] for cid in ids if cid in sources}

    def get_chunks_by_source(self, source_id: str) -> list[Chunk]:
        """Return all Chunks belonging to source_id, in insertion order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM chunks WHERE source_id = ?;", (source_id,)
            ).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def pdf_passage_texts(self, source_id: str) -> list[tuple[str, str]]:
        """Bound supplemental phrase search to small PDFs, without loading asset metadata."""
        remaining = 1_000_000
        passages = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT chunk_id, text FROM chunks WHERE source_id = ? AND modality = 'pdf' ORDER BY rowid",
                (source_id,),
            )
            for chunk_id, text in rows:
                remaining -= len(text)
                if remaining < 0:
                    return []
                passages.append((chunk_id, text))
        return passages

    def _clear_keywords(self) -> None:
        self._pdf_keywords.clear()
        if self._presentation_keywords is not None:
            self._presentation_keywords.clear()

    def correct_pdf_query(self, indexed_ids: list[str], query: str) -> str:
        """Use only this workspace's indexed PDF vocabulary for search corrections."""
        with self._lock:
            return self._pdf_keywords.correct_query(self._conn, indexed_ids, query)

    def pdf_keyword_ids(self, rows: list[str], query: str, limit: int, source_id: str | None = None) -> list[str]:
        with self._lock:
            return self._pdf_keywords.search(self._conn, rows, query, limit, source_id)

    def presentation_keyword_ids(self, rows: list[str], expression: str, limit: int) -> list[str]:
        with self._lock:
            if self._presentation_keywords is None:
                self._presentation_keywords = PresentationKeywords()
            return self._presentation_keywords.search(self._conn, rows, expression, limit)

    def complementary_slide_ids(self, rows: list[str], query: str, excluded: set, limit: int) -> list[str]:
        with self._lock:
            if self._presentation_keywords is None:
                self._presentation_keywords = PresentationKeywords()
            # Keep eligibility, membership, parent postings and the original passages in one database snapshot.
            self._conn.execute("SAVEPOINT slide_keyword_snapshot")
            try:
                return self._presentation_keywords.slide_ids(self._conn, rows, query, excluded, limit)
            finally:
                self._conn.execute("RELEASE slide_keyword_snapshot")

    def source_filenames(self, modality: str | None = None) -> dict[str, str]:
        """Read one original name per source without loading the document bodies."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT source_id, json_extract(metadata, '$.original_filename') AS filename "
                "FROM chunks WHERE (? IS NULL OR modality = ?) GROUP BY source_id", (modality, modality)
            ).fetchall()
        return {row["source_id"]: row["filename"] for row in rows if isinstance(row["filename"], str)}

    def presentation_filenames(self) -> dict[str, str]:
        return {sid: name for sid, name in self.source_filenames("office").items() if name.lower().endswith(".pptx")}

    def pdf_chunk_ids(self, source_id: str) -> set[str]:
        with self._lock:
            return {row[0] for row in self._conn.execute(
                "SELECT chunk_id FROM chunks WHERE source_id = ? AND modality = 'pdf'", (source_id,)
            )}

    def has_pdf(self) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM chunks WHERE modality = 'pdf' LIMIT 1").fetchone() is not None

    def pdf_page_candidates(self, first: int, last: int, source_id: str | None = None) -> list[tuple[str, str, int, int]]:
        """Read page bounds without loading bodies. Named queries can use idx_source_id."""
        scope = "AND source_id = ?" if source_id is not None else ""
        params = (source_id, last, first) if source_id is not None else (last, first)
        with self._lock:
            rows = self._conn.execute(
                "SELECT chunk_id, source_id, "
                "coalesce(json_extract(metadata, '$.page_start'), json_extract(metadata, '$.page_number')) AS lo, "
                "coalesce(json_extract(metadata, '$.page_end'), json_extract(metadata, '$.page_start'), "
                "json_extract(metadata, '$.page_number')) AS hi "
                f"FROM chunks WHERE modality = 'pdf' {scope} AND lo <= ? AND hi >= ? "
                "AND 0 < lo AND lo <= hi AND hi <= 1000000 LIMIT 4096",
                params,
            )
            return [(cid, source, lo, hi) for cid, source, lo, hi in rows if type(lo) is int and type(hi) is int]

    def visible_chunk_sources(self) -> dict[str, str]:
        with self._lock:
            return dict(self._conn.execute(f"SELECT chunk_id, source_id FROM chunks WHERE {VISIBLE_PASSAGE}"))

    def document_count(self) -> int:
        with self._lock:
            return self._conn.execute(f"SELECT count(DISTINCT source_id) FROM chunks WHERE {VISIBLE_PASSAGE}").fetchone()[0]

    def pdf_section_starts(self, source_id: str | None = None) -> list[tuple[str, str]]:
        """Only the heading's own page, not every split that inherits the same title."""
        with self._lock:
            return [(key, title) for key, title in self._conn.execute(
                "SELECT chunk_id, substr(json_extract(metadata, '$.section_title'), 1, 200) "
                "FROM chunks WHERE modality = 'pdf' AND (? IS NULL OR source_id = ?) "
                "AND json_extract(metadata, '$.section_title_page') = json_extract(metadata, '$.page_start') "
                "AND json_type(metadata, '$.section_title') = 'text' ORDER BY rowid",
                (source_id, source_id),
            )]

    def chunks_on_slide(self, source_id: str, slide: int, limit: int) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM chunks WHERE source_id = ? AND json_extract(metadata, '$.slide_number') = ? "
                f"AND {VISIBLE_PASSAGE} "
                "ORDER BY CASE json_extract(metadata, '$.content_kind') WHEN 'slide_text' THEN 0 "
                "WHEN 'notes' THEN 1 ELSE 2 END, rowid LIMIT ?", (source_id, slide, limit)
            ).fetchall()
        return [_row_to_chunk(row) for row in rows]

    def get_first_chunk_by_source(self, source_id: str) -> Chunk | None:
        """Return one Chunk for source_id (cheap provenance lookup), or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chunks WHERE source_id = ? LIMIT 1;", (source_id,)
            ).fetchone()
        return _row_to_chunk(row) if row else None

    def get_all_chunks(self) -> list[Chunk]:
        """Return every Chunk in the store."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM chunks;").fetchall()
        return [_row_to_chunk(r) for r in rows]

    def count(self) -> int:
        """Return total number of chunks in the store."""
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM chunks;").fetchone()[0]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._clear_keywords()
            self._conn.close()

    def __enter__(self) -> "DocumentStore":
        return self

    def __exit__(self, *_) -> None:
        self.close()
