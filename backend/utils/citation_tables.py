"""Locate exact source rows and column labels for citations to tabular evidence."""

from dataclasses import dataclass
import re


_QUALIFIED = re.compile(
    r"\b(?:no|not|never|except|than|above|below|over|under|between|versus|compared|"
    r"exceeds?|at least|at most|up to|approximately|almost)\b|n['’]t\b|[<>≤≥≠≈~]"
)
_QUANTITY = re.compile(r"(?<![\w.−+-])[−+-]?\d+(?:\.\d+)?(?!\w|\.\d)")


def _table_cells(line: str) -> tuple[str, ...]:
    """Office exports use bare pipes; Markdown tables may also have outer pipes."""
    line = line.strip()
    if "|" not in line or not (line.startswith("|") or " | " in line):
        return ()
    return tuple(" ".join(cell.split()) for cell in line.removeprefix("|").removesuffix("|").split("|"))


@dataclass(frozen=True)
class TableRow:
    cells: tuple[str, ...]
    span: tuple[int, int]


def passage_tables(text: str) -> list[list[TableRow]]:
    tables = []
    rows: list[TableRow] = []
    for line in re.finditer(r"[^\n]+", text):
        if not line[0].strip():
            continue
        cells = _table_cells(line[0])
        if len(rows) == 1 and len(cells) == len(rows[0].cells) + 1:
            head = rows[0]
            original = text[slice(*head.span)].strip()
            # A bare Office header with an empty corner starts with a pipe.
            # Its data row disambiguates this from a Markdown border.
            if original.startswith("|") and not original.endswith("|") and not line[0].lstrip().startswith("|"):
                rows[0] = TableRow(("", *head.cells), head.span)
        if rows and len(cells) != len(rows[0].cells):
            if len(rows) > 1:
                tables.append(rows)
            rows = []
        if len(cells) >= 2:
            if len(rows) > 2 and _separator_row(cells):
                # A second Markdown separator starts a new table of the same width.
                tables.append(rows[:-1])
                rows = rows[-1:]
            rows.append(TableRow(cells, line.span()))
    if len(rows) > 1:
        tables.append(rows)
    return tables


def _separator_row(cells: tuple[str, ...]) -> bool:
    return all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def table_evidence(tables: list[list[TableRow]], quote: str,
                    span: tuple[int, int] | None) -> list[tuple[int, int]]:
    """Resolve copied rows in a single table and preserve the labels on numeric cells."""
    matches = []
    if span is None:
        requested = [_table_cells(line) for line in quote.splitlines() if line.strip()]
        if not requested or any(len(cells) < 2 for cells in requested):
            return []
        requested = [cells for cells in requested if not _separator_row(cells)]
        if not requested:
            return []
    for rows in tables:
        if span is not None:
            hits = [i for i, row in enumerate(rows) if row.span[0] <= span[0] < span[1] <= row.span[1]]
        else:
            positions = [[i for i, row in enumerate(rows) if row.cells == cells] for cells in requested]
            if any(not indexes for indexes in positions):
                continue
            if any(len(indexes) != 1 for indexes in positions):
                return []
            hits = [indexes[0] for indexes in positions]
            if hits != sorted(set(hits)):
                continue
        if hits:
            matches.append((rows, hits))
    if len(matches) != 1:
        return []
    rows, hits = matches[0]
    spans = [rows[i].span for i in hits]
    # Without Markdown separators, infer a heading only above numeric data.
    if 0 not in hits and (_separator_row(rows[1].cells) or any(
        re.search(r"[^\W\d_]", heading) and all(
            re.match(r"^[\[(]?[+−-]?\d", row.cells[col]) for row in rows[1:max(hits) + 1]
        ) for col, heading in enumerate(rows[0].cells)
    )):
        spans.append(rows[0].span)
    return spans if all(end - start <= max(480, len(quote)) for start, end in spans) else []


def stated_table_row(tables: list[list[TableRow]], statement: str) -> tuple[int, int] | None:
    """Recover an explicit row key, column name and numeric value from a cited statement."""
    def normalize(value: str) -> str:
        return re.sub(r"\s*,\s*", ",", " ".join(value.casefold().split()))

    statement = normalize(statement.replace("［", "[").replace("］", "]"))
    if _QUALIFIED.search(statement):
        return None
    if not any(c.isdigit() for c in statement):
        return None
    matches = []
    for rows in tables:
        for row in rows[1:]:
            key = normalize(row.cells[0])
            if len(key) < 3 or key not in statement or not re.search(
                r"(?<!\w)" + re.escape(key) + r"(?!\w)", statement
            ):
                continue
            # More than one row key in scope makes attribution ambiguous.
            matched = None
            clauses = re.split(r"(?<=[.!?])\s+|[,;]|\band\b", statement.replace(key, " "))
            for clause in clauses:
                quantities = list(_QUANTITY.finditer(clause))
                if len(quantities) != 1:
                    continue
                value = quantities[0]
                label = re.search(r"([^\W\d_]{3,})(?:\s+(?:is|was|of|equals?))?[\s:=*$]*$",
                                  clause[:value.start()])
                if not label:
                    continue
                columns = [i for i, heading in enumerate(rows[0].cells[1:], 1)
                           if label[1] in re.findall(r"[^\W\d_]{3,}", heading.casefold())]
                if len(columns) == 1 and value[0] == row.cells[columns[0]]:
                    matched = row.span
            matches.append(matched)
            if len(matches) > 1:
                return None
    return matches[0] if matches else None
