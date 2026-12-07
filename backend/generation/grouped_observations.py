"""Read explicit observation frequencies from an exercise without inferring its statistical model."""

import re

from backend.generation.calculator import parse_quantity

CARDINALS = {word: count for count, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split()
)}
_COUNT = r"(?:[0-9]{1,6}|" + "|".join(CARDINALS) + ")"
_NOUN = r"(?:records?|observations?|measurements?|readings?|items?|samples?|entries|entry)"
_VALUE = r"[+−-]?(?:[0-9]{1,8}(?:\.[0-9]{1,6})?|\.[0-9]{1,6})(?:/[0-9]{1,6})?"
_UNIT = r"(?:%|°[CF]|(?!and\b|or\b|to\b|at\b)[^\W\d_][\w/µ²³⁻-]{0,15})"
_MEASURE = (rf"(?:at|with|of|ha(?:ve|s)|takes?(?:\s+(?:the\s+)?value)?)\s+"
            rf"(?:(?P<name>[A-Za-z]\w{{0,15}})\s*=\s*)?(?P<value>{_VALUE})(?![\w/]|\.\d)"
            rf"(?:[ \t]*(?P<unit>{_UNIT}))?")
_FIRST = re.compile(rf"(?<![\w./+−-])(?P<count>{_COUNT})\s+{_NOUN}\s+{_MEASURE}", re.I)
_NEXT = re.compile(rf"\s*(?:,\s*(?:and\s+)?|;\s*(?:and\s+)?|and\s+)(?P<count>{_COUNT})"
                   rf"(?:\s+{_NOUN})?\s+{_MEASURE}", re.I)


def input_note(question: str) -> str:
    """Report the empirical weights of a single, contiguous list of measured outcomes."""
    if len(question) > 12000 or not (first := _FIRST.search(question)):
        return ""
    groups = []
    match = first
    while match:
        if len(groups) == 8 or match["name"] != first["name"] or match["unit"] != first["unit"]:
            return ""
        count_text = match["count"].lower()
        count = CARDINALS[count_text] if count_text in CARDINALS else int(count_text)
        try:
            value = parse_quantity(match["value"])
        except (ValueError, ZeroDivisionError):
            return ""
        # Ranges are not individual observed outcomes.
        if re.match(r"\s*(?:[-–—]\s*\d|to\s+\d)", question[match.end():], re.I):
            return ""
        groups.append((value, count))
        end = match.end()
        match = _NEXT.match(question, end)
    tail = question[end:].lstrip()
    if (len(groups) < 2 or _FIRST.search(question, end)
            or (tail and tail[0] not in ".;?!,")
            or re.match(rf"[,;]\s*(?:and\b|or\b|{_COUNT}\b|another\b|remaining\b|some\b|other\b)", tail, re.I)):
        return ""
    total = sum(count for _, count in groups)
    if not total or len({value for value, _ in groups}) != len(groups):
        return ""
    unit = " " + first["unit"] if first["unit"] else ""
    details = ", ".join(f"value {value}{unit}: {count}/{total}" for value, count in groups)
    mean = sum(value * count for value, count in groups) / total
    return (f"Among the explicitly grouped observations the empirical frequencies are {details}. "
            f"Their count-weighted mean is {mean}{unit}. These are data frequencies. "
            "When conditioning a uniformly sampled observation, multiply each frequency by its stated "
            "likelihood before normalizing. A question sampling categories uniformly uses category weights instead.")
