"""Disposable BM25 postings for the PDFs in a workspace's vector index."""

from __future__ import annotations

import logging
import re
import sqlite3

logger = logging.getLogger(__name__)

STOP_WORDS = frozenset(
    "and are as at be by can do does each for from given how if in into is it its of on or "
    "should than that the their then these this to use what when where which why with would".split()
)
_MAX_INDEX_BYTES = 64 * 1024 * 1024
_LOCAL_HEADING = (
    "CASE WHEN json_type(metadata, '$.section_title') = 'text' "
    "AND json_extract(metadata, '$.section_title_page') = json_extract(metadata, '$.page_start') "
    "THEN substr(json_extract(metadata, '$.section_title'), 1, 200) END"
)
# Skip literal searches, paths, filenames, acronyms and structured identifiers.
_LITERAL = re.compile(r"""["“”‘`]|(?<!\w)'|://|\.\w{1,12}\b""")
_WORD = re.compile(r"(?<![\w./@+-])[A-Za-z][a-z]{7,31}(?![\w/@+-]|\.\w)")


def keyword_expression(question: str) -> str:
    """Quote only word tokens and bound the number of FTS5 clauses."""
    words = dict.fromkeys(w for w in re.findall(r"[^\W_]+", question.casefold()) if len(w) > 1 and w not in STOP_WORDS)
    return " OR ".join(f'"{word}"' for word in list(words)[:128])


def _first_hit(db: sqlite3.Connection, words: set[str]) -> int | None:
    if not words:
        return None
    expression = " OR ".join(f'"{word}"' for word in sorted(words))
    hit = db.execute("SELECT rowid FROM passages WHERE passages MATCH ? LIMIT 1",
                     ("{heading body} : (" + expression + ")",)).fetchone()
    return hit[0] if hit else None


def _correct_word(db: sqlite3.Connection, store: sqlite3.Connection, ids: list[str], word: str) -> str:
    if _first_hit(db, {word}) is not None:
        return word
    swaps = {word[:i] + b + a + word[i + 2:] for i, (a, b) in enumerate(zip(word, word[1:])) if a != b}
    row = _first_hit(db, swaps)
    if row is None:
        return word
    # Porter stemming can match a related word. Require a literal spelling on
    # the matched page and reject any competing swap anywhere in the index.
    page = store.execute(f"SELECT text, {_LOCAL_HEADING} FROM chunks WHERE chunk_id = ? AND modality = 'pdf'",
                         (ids[row],)).fetchone()
    if not page:
        return word
    printed = swaps.intersection(re.findall(r"[^\W_]+", " ".join(filter(None, page)).casefold()))
    if len(printed) != 1 or _first_hit(db, swaps - printed) is not None:
        return word
    return printed.pop()


class PDFKeywords:
    """Accessed under the owning DocumentStore's connection lock."""

    def __init__(self) -> None:
        self._db: sqlite3.Connection | None = None
        self._ids: list[str] | None = None
        self._sources: dict[str, int] = {}
        self._filename_terms: set[str] = set()
        self._data_version = -1
        self._available = True

    def clear(self) -> None:
        if self._db is not None:
            self._db.close()
        self._db = None
        self._ids = None
        self._sources.clear()
        self._filename_terms.clear()

    def _build(self, store: sqlite3.Connection, ids: list[str]) -> None:
        # A single cursor reads a consistent snapshot. Repeated headings on
        # later pages are inherited metadata, not text printed on that page.
        rows = store.execute(f"SELECT chunk_id, source_id, text, {_LOCAL_HEADING}, "
                             "json_extract(metadata, '$.original_filename') FROM chunks WHERE modality = 'pdf'")
        positions = {cid: i for i, cid in enumerate(ids)}
        # An unnamed database is deleted on close. Store only postings, with
        # the vector row as the original ID lookup and stable score tiebreaker.
        db = sqlite3.connect("", check_same_thread=False)
        try:
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
            db.execute(f"PRAGMA max_page_count = {_MAX_INDEX_BYTES // page_size}")
            db.execute("CREATE VIRTUAL TABLE passages USING fts5(heading, body, paper, content='', "
                       "tokenize='porter unicode61')")
            remaining = _MAX_INDEX_BYTES
            for cid, source, body, heading, filename in rows:
                if cid not in positions:
                    continue
                # As in keyword_expression(), casefold expands PDF ligatures
                # such as ﬁ and ﬂ. Source text and quote offsets stay intact.
                body = body.casefold()
                heading = heading.casefold() if heading else None
                remaining -= len(body.encode("utf-8"))
                if remaining < 0:
                    return
                if source not in self._sources and isinstance(filename, str):
                    self._filename_terms.update(re.findall("[a-z]{8,32}", filename.casefold()))
                paper = self._sources.setdefault(source, len(self._sources))
                db.execute("INSERT INTO passages(rowid, heading, body, paper) VALUES (?, ?, ?, ?)",
                           (positions[cid], heading, body, paper))
            db.commit()
            self._db = db
        finally:
            if self._db is not db:
                self._sources.clear()
                self._filename_terms.clear()
                db.close()

    def _prepare(self, store: sqlite3.Connection, ids: list[str]) -> sqlite3.Connection | None:
        if not self._available or not ids:
            return None
        # VectorIndex replaces its ID list on mutation. Local writes clear
        # this cache, and data_version catches writes from other connections.
        version = store.execute("PRAGMA data_version").fetchone()[0]
        if self._ids is not ids or self._data_version != version:
            self.clear()
            self._ids, self._data_version = ids, version
            try:
                self._build(store, ids)
            except sqlite3.OperationalError as error:
                if "no such module: fts5" in str(error).lower():
                    self._available = False
                logger.warning("PDF keyword index unavailable, using vector search (%s).", error)
        return self._db

    def correct_query(self, store: sqlite3.Connection, ids: list[str], query: str) -> str:
        """Correct unambiguous adjacent swaps in long words for retrieval only."""
        if _LITERAL.search(query) or not _WORD.search(query):
            return query
        db = self._prepare(store, ids)
        if db is None:
            return query

        def replace(match: re.Match[str]) -> str:
            token = match[0]
            word = token.lower()
            if word in self._filename_terms:
                return token
            corrected = _correct_word(db, store, ids, word)
            return corrected.capitalize() if token[0].isupper() else corrected

        return _WORD.sub(replace, query, count=12)

    def search(self, store: sqlite3.Connection, ids: list[str], query: str, limit: int,
               source_id: str | None = None) -> list[str]:
        if limit <= 0 or not (expression := keyword_expression(query)):
            return []
        db = self._prepare(store, ids)
        if db is None:
            return []
        # The numeric paper posting filters before LIMIT and has zero BM25
        # weight. A user's search terms can only match real headings and text.
        match = "{heading body} : (" + expression + ")"
        if source_id is not None:
            if source_id not in self._sources:
                return []
            match += f' AND paper : "{self._sources[source_id]}"'
        hits = db.execute(
            "SELECT rowid FROM passages WHERE passages MATCH ? ORDER BY bm25(passages,3,1,0), rowid LIMIT ?",
            (match, limit),
        )
        return [ids[row[0]] for row in hits]
