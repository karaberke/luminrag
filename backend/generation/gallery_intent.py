"""Resolve implicit appearance questions to labeled alternatives in the packed slide evidence."""

import re

from PIL import ImageColor

from backend.generation.panel_labels import caption_offsets, faces_panel, native_labels, valid_slide_box
from backend.schemas import Chunk
from backend.utils.citation_tables import passage_tables

_ALTERNATIVE = re.compile(
    r"\bwhich\s+(?:of\s+)?(?:(?:the|two|three|four|labell?ed|printed|marked)\s+)*"
    r"(?P<subject>[^\W\d_]{2,30})\s+(?:has|have|is|are|contains?|shows?|features?|looks?|appears?)\s+",
    re.I,
)
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_PRINTED_SERIES = re.compile(r"^(.+?)\s*[-:#]?\s+(?:\d+|[a-z]|[ivx]+)$", re.I)
_APPEARANCE = re.compile(
    r"\b(?:colou?r(?:ed|s)?|hues?|stripes?|striped|patterns?|textur\w*|ribbed|woven|speckled|"
    r"rough|smooth|shiny|matte|glossy|curved|curled|rounded|shaped|silhouettes?|outlines?|"
    r"surface|finish|glaze|foreground|background)\b"
    r"|\b(?:along|near|at|around|on|across)\s+(?:(?:the|its|their|a|one|outer|inner|upper|lower|top|bottom|left|right)\s+){0,3}"
    r"(?:edg(?:e|es)|rim|corner|tip|base|side|top|bottom|cent(?:er|re))\b",
    re.I,
)
_STOP = frozenset("the an a its or and in on of with has have is are does it that appears to be".split())


_QUALIFIED = re.compile(
    r"\b(?:not|no|neither|never|unclear|unknown|might|may|if|whether|except|or)\b|n['’]t\b"
)
_STATES = re.compile(r"\s*(?:[—–:]|(?:is|are|has|have|shows?|contains?|features?|looks?|appears?)\b)")


_LABEL = r"([^\W_][\w '’\-–—]{0,64}?)"
_PREDICATE = r"(?:has|is|shows?|contains?|features?|appears?|looks?)\s+"
_CHOICES = (
    re.compile(rf"\bbetween\s+{_LABEL}\s+and\s+{_LABEL}\s*,?\s*which\s+(?:one\s+)?{_PREDICATE}", re.I),
    re.compile(rf"\bwhich\s+(?:one\s+)?of\s+{_LABEL}\s+(?:or|and)\s+{_LABEL}\s+{_PREDICATE}", re.I),
)


def _base(word):
    return word.casefold().removesuffix("s")


def _stated_attributes(text, labels, label_pattern):
    lines = text.casefold().splitlines()
    for line in lines:
        for clause in re.split(r"[.!?;]", line):
            matches = list(label_pattern.finditer(clause))
            if (
                len(matches) == 1
                and _STATES.match(clause[matches[0].end() :])
                and not _QUALIFIED.search(clause)
            ):
                value = clause[matches[0].end() :]
                for attribute in re.split(r",|\b(?:and|but|while|whereas)\b", value):
                    yield matches[0][0], set(_WORD.findall(attribute))
    # In a native table the row key, column heading and cell jointly describe one alternative.
    for table in passage_tables(text.casefold()) if "|" in text else ():
        for row in table[1:]:
            for heading, value in zip(table[0].cells[1:], row.cells[1:], strict=True):
                name = row.cells[0] if row.cells[0] in labels else heading
                field = heading if name == row.cells[0] else row.cells[0]
                if name in labels and not _QUALIFIED.search(value):
                    yield name, set(_WORD.findall(f"{field} {value}"))
    # Separate label/value lines are trustworthy when the same layout repeats for consecutive labels.
    for i in range(len(lines) - 3):
        first, value, second, value2 = (line.strip() for line in lines[i : i + 4])
        if first in labels and second in labels and first != second:
            for name, description in ((first, value), (second, value2)):
                if (
                    description
                    and not label_pattern.search(description)
                    and not _QUALIFIED.search(description)
                ):
                    yield name, set(_WORD.findall(description))


def _named_choice(question):
    for pattern in _CHOICES:
        match = pattern.search(question)
        if match:
            left, right = (name.strip().casefold() for name in match.groups())
            if left != right:
                return frozenset((left, right)), question[match.end() :]
    return None


def _appearance_terms(text):
    predicate = re.split(r"[?!.;]", text, maxsplit=1)[0]
    terms = set(_WORD.findall(predicate.casefold())) - _STOP
    return terms if _APPEARANCE.search(predicate) or not terms.isdisjoint(ImageColor.colormap) else set()


def _requested_alternatives(inquiry):
    choice = _named_choice(inquiry)
    if choice:
        alternatives, predicate = choice
        terms = _appearance_terms(predicate)
        return (alternatives, None, [terms]) if terms else None
    requests = list(_ALTERNATIVE.finditer(inquiry))
    if not requests:
        return None
    targets = {_base(r["subject"]) for r in requests}
    if len(targets) != 1:
        return None
    predicates = []
    for i, match in enumerate(requests):
        end = requests[i + 1].start() if i + 1 < len(requests) else len(inquiry)
        terms = _appearance_terms(inquiry[match.end() : end])
        if not terms:
            return None
        predicates.append(terms)
    return None, next(iter(targets)), predicates


_SELECTION = re.compile(r"\b(?:which|choose|identify|select|pick|or)\b", re.I)
_GENERIC_TITLE = frozenset(
    "example examples comparison comparisons result results slides slide samples sample study gallery "
    "illustration images photos pictures figures designs cases test outputs versions different from with "
    "between using these those the and for".split()
)
_PROPERTY_START = re.compile(
    r"\b(?:is|are|was|were|has|have|shows?|contains?|features?|carries|bearing|with|uses?)\s+", re.I
)
_QUERY_FILLER = frozenset(
    "which one ones it this that these those choice or choose select pick name identify".split()
)


def _title_words(title):
    return {
        _base(word)
        for word in _WORD.findall(title.casefold())
        if len(word) > 2 and word not in _GENERIC_TITLE
    }


def _caption_groups(chunks):
    boxes = {}
    for chunk in chunks:
        meta = chunk.metadata
        if (
            meta.get("content_kind") == "picture"
            and not chunk.hidden_picture
            and valid_slide_box(box := meta.get("picture_box"))
        ):
            boxes.setdefault((chunk.source_id, meta.get("slide_number")), []).append(box)
    for chunk in chunks:
        meta = chunk.metadata
        key = chunk.source_id, meta.get("slide_number")
        if meta.get("content_kind") != "slide_text" or type(key[1]) is not int or len(boxes.get(key, ())) < 2:
            continue
        per_picture = {}
        for name, bounds in native_labels(chunk):
            if len(caption_offsets(chunk.text, name)) != 1:
                continue
            facing = [i for i, box in enumerate(boxes[key]) if faces_panel(bounds, box)]
            if len(facing) == 1:
                per_picture.setdefault(facing[0], []).append(name)
        names = {items[0] for items in per_picture.values() if len(items) == 1}
        if len(names) >= 2:
            yield key, names, str(meta.get("slide_title") or "").strip()


def _phrase(text):
    return r"(?<!\w)" + re.escape(text.casefold()) + r"(?!\w)"


_ARTICLES = {"a", "an", "the"}


def _without_topic_reference(question, title):
    # Source headings may have punctuation or articles that readers omit when naming the slide.
    words = [word for word in _WORD.findall(title[:240].casefold()) if word not in _ARTICLES]
    if not words:
        return question
    separator = r"(?:[\W_]+(?:(?:a|an|the)\b[\W_]+)?)"
    heading = r"(?<!\w)" + separator.join(map(re.escape, words)) + r"(?!\w)"
    return re.sub(heading, " ", question, flags=re.I)


def _unstated_properties(query, used_labels, title):
    remaining = query.casefold()
    for wording in used_labels:
        remaining = re.sub(_phrase(wording), " ", remaining)
    topics = _title_words(title)
    predicates = []
    for clause in re.split(r"[?.!;,:—]", remaining):
        parts = _PROPERTY_START.split(clause, maxsplit=1)
        value = parts[-1]
        if len(parts) == 1:
            # A standalone topic introduction ("In the weave-pattern study, …") supplies no property.
            if not _SELECTION.search(clause) and _title_words(clause) & topics:
                continue
        terms = _appearance_terms(value) - _QUERY_FILLER
        if terms:
            predicates.append(terms)
        elif len(parts) > 1 and _SELECTION.search(clause):
            substantive = (
                set(_WORD.findall(value))
                - _STOP
                - _QUERY_FILLER
                - {word for name in used_labels for word in _WORD.findall(name.casefold())}
            )
            if substantive:
                # A selection with its own nonvisual criterion does not borrow appearance from its preamble.
                return []
    return predicates


def implicit_gallery(question: str, chunks: list[Chunk]) -> tuple[tuple[str, int], set[str]] | None:
    """Find one visible slide and its requested labels when text leaves a visual property unresolved."""
    inquiry = question[:2000]
    folded_query = inquiry.casefold()
    if not _SELECTION.search(inquiry) or not (
        _APPEARANCE.search(inquiry) or not set(_WORD.findall(folded_query)).isdisjoint(ImageColor.colormap)
    ):
        return None
    requested = _requested_alternatives(inquiry)
    alternatives, family, _ = requested or (None, None, [])
    question_words = _title_words(inquiry)
    by_key = {}
    for key, captions, title in _caption_groups(chunks):
        referenced = {name for name in captions if re.search(_phrase(name), folded_query)}
        if alternatives and {name.casefold() for name in referenced} != alternatives:
            continue
        series = {
            name
            for name in captions
            if (match := _PRINTED_SERIES.fullmatch(name.strip())) and _base(match[1]) == family
        }
        explicit_title = bool(len(title) >= 3 and re.search(_phrase(title), folded_query))
        shared = question_words & _title_words(title)
        title_score = max((len(token) for token in shared), default=0)
        scoped = explicit_title or len(shared) >= 2 or title_score >= 5
        if len(referenced) >= 2:
            labels = referenced
        elif len(series) >= 2:
            labels = series
        elif scoped:
            labels = captions
        else:
            continue
        # A quoted title takes precedence, then named captions, then topic words.
        score = (explicit_title, len(referenced) >= 2, scoped)
        if not scoped and re.search(r'["“][^"”\n]+["”]', inquiry) and not referenced:
            continue
        by_key[key] = score, labels, title
    if not by_key:
        return None
    best = max(score for score, _, _ in by_key.values())
    selected = [key for key, (score, _, _) in by_key.items() if score == best]
    if len(selected) != 1:
        return None
    key = selected[0]
    _, labels, title = by_key[key]
    property_query = _without_topic_reference(inquiry, title)
    requested = _requested_alternatives(property_query)
    predicates = requested[2] if requested else _unstated_properties(property_query, labels, title)
    if not predicates:
        return None
    folded = {label.casefold() for label in labels}
    label_pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, folded)) + r")(?!\w)")
    descriptions = [
        description
        for chunk in chunks
        if (chunk.source_id, chunk.metadata.get("slide_number")) == key
        for description in _stated_attributes(chunk.text, folded, label_pattern)
    ]
    if all(len({label for label, words in descriptions if terms <= words}) == 1 for terms in predicates):
        return None
    return key, labels
