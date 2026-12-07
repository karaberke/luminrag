"""A disposable SQLite keyword index for a presentation-only collection."""

from __future__ import annotations

import logging
import sqlite3

from backend.db.slide_keywords import VISIBLE_PASSAGE, SlideKeywords

logger = logging.getLogger(__name__)

# Larger collections keep the existing vector path. The temporary file contains
# only postings, with a bounded SQLite page cache while building or querying it.
_MAX_INDEX_BYTES = 64 * 1024 * 1024


class PresentationKeywords:
    """Owned by a DocumentStore and always accessed under its connection lock."""

    def __init__(self) -> None:
        self._db: sqlite3.Connection | None = None
        self._ids: list[str] | None = None
        self._data_version = -1
        self._available = True
        self._slides: SlideKeywords | None = None
        self._slides_unavailable = False

    def clear(self) -> None:
        if self._db is not None:
            self._db.close()
        self._db = None
        self._ids = None
        self._slides = None
        self._slides_unavailable = False

    def _prepare(self, store: sqlite3.Connection, ids: list[str]) -> None:
        if not self._available or not ids:
            return
        # Detect commits from another connection as well as local publication.
        version = store.execute("PRAGMA data_version").fetchone()[0]
        if self._ids is not ids or self._data_version != version:
            self.clear()
            self._ids, self._data_version = ids, version
            # Pin all eligibility and text reads to one snapshot during a rebuild.
            store.execute("SAVEPOINT keyword_snapshot")
            try:
                self._build(store, ids)
            except sqlite3.OperationalError as error:
                if "no such module: fts5" in str(error).lower():
                    self._available = False
                logger.warning("Presentation keyword index unavailable; using vector search (%s).", error)
            finally:
                store.execute("RELEASE keyword_snapshot")

    def slide_ids(self, store, ids, query, excluded, limit):
        if not ids:
            return []
        self._prepare(store, ids)
        if self._db is None or self._slides_unavailable:
            return []
        if self._slides is None:
            try:
                with self._db:
                    self._slides = SlideKeywords(self._db, store)
            except (sqlite3.OperationalError, ValueError) as error:
                self._slides_unavailable = True
                logger.warning("Slide keyword index unavailable (%s).", error)
                return []
        return self._slides.representatives(store, query, excluded, limit)

    def search(self, store: sqlite3.Connection, ids: list[str], expression: str, limit: int) -> list[str]:
        if not ids:
            return []
        self._prepare(store, ids)
        if self._db is None:
            return []
        hits = self._db.execute(
            "SELECT rowid FROM passages WHERE passages MATCH ? ORDER BY rank, rowid LIMIT ?",
            (expression, limit),
        )
        return [ids[row[0]] for row in hits]

    def _build(self, store: sqlite3.Connection, ids: list[str]) -> None:
        mixed = store.execute(
            "SELECT 1 FROM chunks WHERE modality != 'office' OR "
            "coalesce(lower(json_extract(metadata, '$.original_filename')), '') NOT LIKE '%.pptx' LIMIT 1"
        ).fetchone()
        if mixed:
            return
        count, size = store.execute("SELECT count(*), sum(length(cast(text AS blob))) FROM chunks").fetchone()
        if count != len(ids) or size > _MAX_INDEX_BYTES:
            return
        # An unnamed SQLite database is private to this connection and deleted
        # on close. Store vector row numbers so tied BM25 hits follow index order
        # even after a backup import or a replacement changed SQLite row order.
        db = sqlite3.connect("", check_same_thread=False)
        try:
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
            db.execute(f"PRAGMA max_page_count = {_MAX_INDEX_BYTES // page_size}")
            db.execute("CREATE VIRTUAL TABLE passages USING fts5(text, content='', tokenize='porter unicode61')")
            positions = {cid: i for i, cid in enumerate(ids)}
            # Keep every vector row for membership validation, but a hidden
            # placement must never supply words that select a slide.
            rows = store.execute(f"SELECT chunk_id, CASE WHEN {VISIBLE_PASSAGE} THEN text ELSE '' END FROM chunks")
            inserted = db.executemany("INSERT INTO passages(rowid, text) VALUES (?, ?)",
                                      ((positions[cid], text) for cid, text in rows if cid in positions))
            if inserted.rowcount == len(ids):
                db.commit()
                self._db = db
        finally:
            if self._db is not db:
                db.close()
