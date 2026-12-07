"""Retrieve complementary slide passages for compound presentation questions."""

from __future__ import annotations

from collections import Counter
from itertools import chain, groupby
import math
import re
import sqlite3

_WORD = re.compile(r"[^\W\d_]+(?:\d+[a-z]*)?", re.I)
_CLAUSE = re.compile(
    r"\([a-h]\)\s*|[!?;]|\.\s+(?=[A-Z])|\b(?:and (?:why|how|what|which)|but (?:why|how|what))\b", re.I
)
_STOP = frozenset(
    (
        "a an and are as at be before by can could did do does during each either for from given has have "
        "how i if in into is it its let many my need of one or our should show so than that the them then "
        "there these they this those to using was we were what when where which while who why will with "
        "would you your"
    ).split()
)
_MAX_VOCABULARY = 100_000
_MAX_SLIDE_CHARS = 256_000
# SQL equivalent of Chunk.hidden_picture for queries that read original rows.
VISIBLE_PASSAGE = (
    "(modality != 'office' OR json_type(metadata, '$.hidden_picture') IS NOT 'true' "
    "OR json_extract(metadata, '$.content_kind') IS NOT 'picture')"
)


def _words(text):
    return [word for m in _WORD.finditer(text) if len(word := m.group().casefold()) > 1 and word not in _STOP]


def _phrases(text):
    previous = None
    for current in _WORD.finditer(text):
        word = current.group().casefold()
        keep = len(word) > 1 and word not in _STOP
        if keep and previous and re.fullmatch(r"[\s\-–]+", text[previous.end() : current.start()]):
            yield previous.group().casefold() + " " + word
        previous = current if keep else None


class SlideKeywords:
    def __init__(self, connection: sqlite3.Connection, store: sqlite3.Connection):
        self.frequency: Counter[str] = Counter()
        self.keys: dict[int, tuple[str, int]] = {}
        self.connection = connection
        connection.execute(
            "CREATE VIRTUAL TABLE slide_words USING fts5(title, body, content='', tokenize='porter unicode61')"
        )
        rows = store.execute(
            "SELECT source_id, json_extract(metadata, '$.slide_number') AS slide, rowid, text, "
            "CASE WHEN json_type(metadata,'$.slide_title')='text' THEN json_extract(metadata,'$.slide_title') END, "
            "CASE WHEN json_type(metadata,'$.section_title')='text' THEN json_extract(metadata,'$.section_title') END, "
            "CASE WHEN json_type(metadata,'$.title')='text' THEN json_extract(metadata,'$.title') END "
            f"FROM chunks WHERE {VISIBLE_PASSAGE} ORDER BY source_id, slide, rowid"
        )
        for key, members in groupby(rows, lambda row: (row[0], row[1])):
            if type(key[1]) is not int or key[1] < 1:
                continue
            # Retain only one bounded slide from the source cursor at a time.
            first = next(members)
            parts = []
            titles = [None, None, None]
            remaining = _MAX_SLIDE_CHARS
            for row in chain((first,), members):
                for i, value in enumerate(row[4:7]):
                    if titles[i] is None and value and value.strip():
                        titles[i] = value[:_MAX_SLIDE_CHARS].strip()
                if remaining > 0:
                    parts.append(row[3][:remaining])
                    remaining -= len(parts[-1]) + 1
            body = "\n".join(parts)
            title = next((t for t in titles if t), body.partition("\n")[0])
            self.frequency.update(set(_words(body + " " + title)))
            if len(self.frequency) > _MAX_VOCABULARY or len(self.keys) >= 32_768:
                raise ValueError("Presentation keyword index reached its size limit")
            connection.execute(
                "INSERT INTO slide_words(rowid,title,body) VALUES(?,?,?)", (first[2], title, body)
            )
            self.keys[first[2]] = key

    def weight(self, word):
        return math.log1p(len(self.keys) / (1 + self.frequency[word]))

    def queries(self, question):
        def important(words, limit):
            return sorted(dict.fromkeys(words), key=self.weight, reverse=True)[:limit]

        words = _words(question)
        if not words:
            return
        yield important(words, 22) + list(_phrases(question))[:12], 1.0
        fragments = [_words(part) for part in _CLAUSE.split(question, maxsplit=12)]
        clauses = [words for words in fragments if len(set(words)) >= 2][:4]
        if len(clauses) > 1:
            for clause in clauses:
                yield important(clause, 8), 1 / len(clauses)

    def representatives(self, store, question, excluded, limit):
        text = question[:3000]
        scores = Counter()
        for words, weight in self.queries(text):
            expression = " OR ".join('"' + word + '"' for word in dict.fromkeys(words))
            rows = self.connection.execute(
                "SELECT rowid FROM slide_words WHERE slide_words MATCH ? ORDER BY bm25(slide_words,3,1),rowid LIMIT 12",
                (expression,),
            )
            for position, (row,) in enumerate(rows):
                scores[row] += weight / (4 + position)
        weights = {word: self.weight(word) for word in dict.fromkeys(_words(text))}
        result = []
        for row, _ in scores.most_common(12):
            key = self.keys[row]
            if key in excluded:
                continue
            members = store.execute(
                "SELECT chunk_id, text FROM chunks WHERE source_id = ? AND json_extract(metadata,'$.slide_number') = ? "
                f"AND {VISIBLE_PASSAGE} ORDER BY rowid LIMIT 64",
                key,
            )
            best = None
            best_score = -1.0
            for cid, passage in members:
                words = Counter(_words(passage[:_MAX_SLIDE_CHARS]))
                relevance = sum(weights[w] * (1 + min(words[w] - 1, 2) * 0.15) for w in weights if w in words)
                relevance /= 1 + 0.10 * math.log1p(sum(words.values()))
                if relevance > best_score:
                    best = cid
                    best_score = relevance
            if best:
                result.append(best)
            if len(result) == limit:
                break
        return result
