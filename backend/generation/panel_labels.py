"""Bind a reconstructed panel's printed caption to the original text passage."""

import re

from backend.schemas import MAX_CHUNK_TEXT_CHARACTERS, CitationSpan


def valid_slide_box(value) -> bool:
    return (isinstance(value, list) and len(value) == 4 and
            all(type(v) in (int, float) and 0 <= v <= 100 for v in value)
            and value[2] > 0 and value[3] > 0 and value[0] + value[2] <= 100.1 and value[1] + value[3] <= 100.1)


def native_labels(chunk):
    """Yield bounded native text boxes that belong to this visible body passage."""
    labels = chunk.metadata.get("slide_labels")
    if chunk.metadata.get("content_kind") != "slide_text" or not isinstance(labels, list):
        return
    for shape in labels[:6]:
        if not isinstance(shape, dict):
            continue
        text, box = shape.get("text"), shape.get("box")
        if isinstance(text, str) and 0 < len(text) <= 85 and text in chunk.text and valid_slide_box(box):
            yield text, box


def faces_panel(label, picture):
    x, y, width, height = label
    px, py, pw, ph = picture
    # A caption can be broader than a narrow photograph or printed across its edge.
    # Shared headers remain unassigned when more than one placement satisfies these bounds.
    if width > 65 or height > 16:
        return False
    overlap = min(x + width, px + pw) - max(x, px)
    if overlap < 0.5 * min(width, pw):
        return False
    gap = max(py - (y + height), y - (py + ph))
    return 0 <= gap <= 12 or gap < 0 and py <= y + height / 2 <= py + ph


def caption_offsets(passage, text):
    """A native shape occupies a whole line or consecutive lines, even if its name occurs in prose."""
    return [m.start(1) for m in re.finditer(r"^[ \t]*(" + re.escape(text) + r")[ \t]*$", passage, re.M)]


def printed_panel_labels(context, panels, labels):
    """A label must align with precisely one panel and occur once on the visible slide."""
    first = context.chunks[panels[0][1]["passage"] - 1]
    bodies = [
        (number, chunk)
        for number, chunk in enumerate(context.chunks, 1)
        if chunk.source_id == first.source_id
        and chunk.metadata.get("content_kind") == "slide_text"
        and chunk.metadata.get("slide_number") == first.metadata.get("slide_number")
    ]
    captions = {}
    for label in labels:
        text = label["text"]
        if not re.search(r"[^\W\d_]", text) or re.fullmatch(
            r"\s*(?:page|slide|lecture)\s*(?:no\.?|#)?\s*\d+\s*", text, re.I
        ):
            continue
        if sum(item["text"].casefold() == text.casefold() for item in labels) != 1:
            continue
        owners = [loc["passage"] for _, loc in panels if faces_panel(label["box_pct"], loc["image_box_pct"])]
        if len(owners) != 1:
            continue
        # Check every visible body before accepting the matching native shape.
        occurrences = [(n, c, offset) for n, c in bodies for offset in caption_offsets(c.text, text)]
        if len(occurrences) != 1:
            continue
        n, chunk, start = occurrences[0]
        if (text, label["box_pct"]) not in native_labels(chunk):
            continue
        end = start + len(text)
        if end <= MAX_CHUNK_TEXT_CHARACTERS:
            captions.setdefault(owners[0], []).append(
                CitationSpan(
                    source_number=n,
                    chunk_id=chunk.id,
                    quote=text,
                    quote_start=start,
                    quote_end=end,
                )
            )
    return {panel: choices[0] for panel, choices in captions.items() if len(choices) == 1}
