"""Deterministic operand identifiers for sourced exercise arithmetic.

Each number the reviewer may use is listed with an identifier tied to its position
in the question (q1, q2, ...), in one numbered excerpt (e<E>_<k>) or in one figure
reading (f<n>_<k>). Expressions name these identifiers; the exact signed value is
substituted locally. This verifies where every operand came from. It does not
verify that the chosen formula is the right one.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from fractions import Fraction
from heapq import merge
from itertools import islice
import json
import logging
import re

from backend.generation.calculator import _SYMBOLS, _display
from backend.generation.axis_conventions import AxisConvention, from_excerpt
from backend.generation.grouped_observations import CARDINALS

logger = logging.getLogger(__name__)

_NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?"
# A sign counts only when attached to the number and not preceded by an operand,
# so "5-3" and "5 - 3" are two unsigned quantities while "T = -3" is negative.
_QUANTITY = re.compile(rf"(?<![\w.)])([-+−]?)({_NUMBER})(?:[ \t]*/[ \t]*({_NUMBER}))?(?!\w|\.\d)")
_WORD_VALUES = {
    **{word: Fraction(count) for word, count in CARDINALS.items()},
    "half": Fraction(1, 2), "quarter": Fraction(1, 4), "twice": Fraction(2), "double": Fraction(2),
    "triple": Fraction(3),
}
_WORD = re.compile(r"\b(?:" + "|".join(_WORD_VALUES) + r")\b", re.I)
_STOP = frozenset(
    "a an and are as at be by each for from if in into is it its of on or over per plus minus than that the "
    "then this to times was were which with".split()
)
_BEFORE_SYMBOL = re.compile(r"([^\s=:,;]{1,32})[ \t]*[=:][ \t]*$")
_BEFORE_WORD = re.compile(r"([^\W\d_]{2,})[ \t]+(?:of|is|was|were|equals)[ \t]+$", re.I)
_AFTER_WORD = re.compile(r"[ \t]*([^\W\d_]{2,})")
_LETTER = re.compile(r"[^\W\d_]")
_PERCENT = re.compile(r"%|\bpercent", re.I)
_EXAMPLE = re.compile(r"\b(?:for example|for instance|e\.g\.|example)\b", re.I)
_FUNCTIONS = frozenset({"sqrt", "ceil", "floor", "abs", "sum", "mean", "min", "max"})
_PER_TEXT = 24
_TOTAL = 160
_TAG_CHARACTERS = 1200
_PICTURE_HEADER = re.compile(r"^Visual reading of the figure in \[\d+\](?: \([^\n]{0,200}, slide (?:\d+|None)\))?: ")
_LABEL_HEADER = re.compile(r"Printed caption from text passage \d+: ")
_IMAGE_REFERENCE = re.compile(r"\b(?:sample|panel|picture|image)\s+#?\d+\b", re.I)


def observation_text(reading: str) -> str:
    """Skip application-added labels and locations before scanning measured image values."""
    header = _PICTURE_HEADER.match(reading)
    if header:
        reading = reading[header.end():]
    elif reading.startswith("Visual reading of the figure in ["):
        return ""
    caption = _LABEL_HEADER.match(reading)
    if not caption:
        return reading
    encoded = reading[caption.end():]
    if not encoded.startswith('"'):
        return ""
    try:
        _, end = json.JSONDecoder().raw_decode(encoded)
    except ValueError:
        return ""
    observation = encoded[end:]
    marker = ". Picture observation: "
    return observation[len(marker):] if observation.startswith(marker) else ""


@dataclass(frozen=True)
class Quantity:
    ref: str
    value: Fraction
    labels: frozenset[str]
    end: int
    evidence_id: int  # 0 for the question, E for an excerpt, -n for a figure reading
    example: bool = False


def _labels(text: str, start: int, end: int) -> frozenset[str]:
    """Symbols or nouns attached to a quantity: 'speed = 2', 'speed of 2', '3 heavy measurements'."""
    labels = set()
    before = text[max(0, start - 48):start]
    if (m := _BEFORE_SYMBOL.search(before)) and _LETTER.search(m[1]):
        labels.add(m[1].strip("()").replace("−", "-").lower())
    if m := _BEFORE_WORD.search(before):
        labels.add(m[1].lower())
    descriptors = []
    position = end
    for _ in range(2):
        m = _AFTER_WORD.match(text, position)
        if not m or m[1].lower() in _STOP:
            break
        descriptors.append(m[1].lower())
        position = m.end()
    if len(descriptors) == 2:
        labels.add(" ".join(descriptors))
    elif descriptors:
        other = re.match(r"\s+(?:and|or|versus)\s+[+-]?\d+\s+([^\W\d_]+)", text[position:], re.I)
        if other and other[1].lower() != descriptors[0]:
            labels.add(descriptors[0])
    return frozenset(label for label in labels if label not in _STOP)


def _numeric_quantities(text: str):
    for m in _QUANTITY.finditer(text):
        if len(m[0]) > 48:
            continue
        try:
            value = Fraction(m[2]) / (Fraction(m[3]) if m[3] else 1)
        except ZeroDivisionError:
            continue
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 512:
            continue
        yield m.start(), m.end(), -value if m[1] in ("-", "−") else value


def _scan(text: str, masks):
    for pattern in masks:
        text = pattern.sub(lambda m: " " * len(m[0]), text)
    words = ((m.start(), m.end(), _WORD_VALUES[m[0].lower()]) for m in _WORD.finditer(text))
    return islice(merge(_numeric_quantities(text), words), _PER_TEXT)


def _literal(value: Fraction) -> str:
    text = _display(abs(value))
    if value < 0:
        return f"(-{text})"
    return f"({text})" if "/" in text else text


@dataclass(frozen=True)
class Resolved:
    expression: str
    operands: set[Fraction]


@dataclass
class OperandTable:
    quantities: dict[str, Quantity] = field(default_factory=dict)
    texts: dict[int, str] = field(default_factory=dict)
    placements: dict[int, list[Quantity]] = field(default_factory=dict)
    axes: dict[int, AxisConvention] = field(default_factory=dict)

    @classmethod
    def build(cls, question: str, context, excerpts, *, question_masks=(), source_masks=()) -> "OperandTable":
        table = cls()
        sources = [(0, question, False, question_masks)]
        for eid, span in enumerate(excerpts, 1):
            sources.append((eid, span.quote, True, source_masks))
        for i, (_, reading) in enumerate(context.registered_figures(), 1):
            sources.append((-i, observation_text(reading), False, (*source_masks, _IMAGE_REFERENCE)))
        tag_characters = 0
        for eid, text, excerpt, masks in sources:
            table.texts[eid] = text
            if excerpt and (axis := from_excerpt(question, text)) is not None:
                table.axes[eid] = axis
            if len(table.quantities) >= _TOTAL or tag_characters >= _TAG_CHARACTERS:
                continue
            prefix = "q" if eid == 0 else (f"e{eid}_" if eid > 0 else f"f{-eid}_")
            example_cue = _EXAMPLE.search(text) if excerpt else None
            for k, (start, end, value) in enumerate(_scan(text, masks), 1):
                if len(table.quantities) >= _TOTAL:
                    break
                ref = f"{prefix}{k}"
                if tag_characters + len(ref) + 2 > _TAG_CHARACTERS:
                    break
                tag_characters += len(ref) + 2
                example = bool(example_cue and example_cue.end() <= start
                               and not re.search(r"[.;!?\n]|\b(?:constant|rule|formula)\b",
                                                 text[example_cue.end():start], re.I))
                item = Quantity(ref, value, _labels(text, start, end), end, eid, example)
                table.quantities[ref] = item
                table.placements.setdefault(eid, []).append(item)
        return table

    def annotate(self, eid: int, text: str) -> str:
        # Insert tags into the reviewer prompt only; verified highlights retain original offsets.
        segments = []
        left = 0
        for item in self.placements.get(eid, ()):
            segments.extend((text[left:item.end], "{" + item.ref + "}"))
            left = item.end
        return "".join([*segments, text[left:]])

    def axis_hints(self) -> str:
        hints = []
        remaining = 720
        for eid, convention in self.axes.items():
            hint = convention.prompt(eid)
            if len(hint) + 1 <= remaining:
                hints.append(hint)
                remaining -= len(hint) + 1
            if len(hints) == 3:
                break
        return "\n".join(hints)

    def resolve(self, expression: str, cited: set[int]) -> Resolved | None:
        """Substitute exact values for identifiers, or return None if provenance fails."""
        expression = expression.strip().translate(_SYMBOLS)
        if not 0 < len(expression) <= 192 or not re.fullmatch(r"[A-Za-z0-9_.,+*/() \t-]+", expression):
            return None
        try:
            nodes = list(ast.walk(ast.parse(expression, mode="eval").body))
        except SyntaxError:
            return None
        if len(nodes) > 96:
            return None
        texts = [self.texts.get(0, ""), *(self.texts[i] for i in cited if i in self.texts)]
        structural = {Fraction(0), Fraction(1)} | ({Fraction(100)} if any(_PERCENT.search(t) for t in texts) else set())
        exponents = {id(n.right) for n in nodes if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow)}
        functions = {id(n.func) for n in nodes if isinstance(n, ast.Call)}
        conventions = [self.axes[eid] for eid in cited if eid in self.axes]
        formula_literals = {}
        if conventions:
            operators = {ast.Div: "/", ast.Mult: "*", ast.Add: "+", ast.Sub: "-"}
            for node in nodes:
                if isinstance(node, ast.BinOp) and (op := operators.get(type(node.op))):
                    allowed = set().union(*(axes.constants(op) for axes in conventions))
                    formula_literals[id(node.right)] = allowed
                    if op in ("+", "*"):
                        formula_literals[id(node.left)] = allowed
        constants_from_formula = set()
        used, edits = [], []
        for node in nodes:
            if isinstance(node, ast.Name):
                if id(node) in functions:
                    if node.id not in _FUNCTIONS:
                        return None
                    if conventions and node.id in {"floor", "ceil"}:
                        rounding = r"\bfloor\b|\bround(?:ed)? down\b|⌊" if node.id == "floor" else r"\bceil(?:ing)?\b|\bround(?:ed)? up\b|⌈"
                        if not any(re.search(rounding, text, re.I) for text in texts):
                            return None
                    continue
                quantity = self.quantities.get(node.id)
                if quantity is None or (quantity.evidence_id and quantity.evidence_id not in cited):
                    logger.info("Operand %s is not listed in the question or a cited excerpt.", node.id)
                    return None
                used.append(quantity)
                edits.append((node.col_offset, node.end_col_offset, _literal(quantity.value)))
            elif isinstance(node, ast.Constant):
                # Bare literals are structural integers or bounded coefficients printed in a signature.
                # Do not construct an exact Fraction from an unvalidated exponent supplied by the model.
                literal = ast.get_source_segment(expression, node) or ""
                if not re.fullmatch(r"[0-9]{1,4}", literal):
                    return None
                value = int(literal)
                if value in formula_literals.get(id(node), ()):
                    constants_from_formula.add(value)
                elif value not in structural and not (id(node) in exponents and value in (2, 3)):
                    logger.info("Unbound literal %s in a calculation; values must use identifiers.", value)
                    return None
        if not used or self._conflict(used):
            return None
        for start, end, text in sorted(edits, reverse=True):
            expression = expression[:start] + text + expression[end:]
        operands = structural | constants_from_formula | {Fraction(2), Fraction(3)}
        for q in used:
            operands |= {abs(q.value), Fraction(abs(q.value.numerator)), Fraction(q.value.denominator)}
        return Resolved(expression, operands)

    def _conflict(self, used: list[Quantity]) -> bool:
        givens = [q for q in self.quantities.values() if q.evidence_id == 0]
        for q in used:
            if not q.evidence_id:
                continue
            if q.example and givens and not _EXAMPLE.search(self.texts[0]):
                logger.info("Operand %s comes from a worked example while the question supplies inputs.", q.ref)
                return True
            if any(g.value != q.value and g.labels & q.labels for g in givens):
                logger.info("Operand %s conflicts with a question input of the same role.", q.ref)
                return True
        return False
