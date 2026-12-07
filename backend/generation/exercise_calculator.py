"""Optional arithmetic requests emitted by the citation reviewer."""

from fractions import Fraction
import re
from typing import Literal

from pydantic import BaseModel, Field

from backend.generation.calculator import evaluate_exercise, named_arithmetic, standalone_arithmetic
from backend.generation.axis_conventions import discrete_extent
from backend.generation.operand_binding import OperandTable

_NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_QUANTITY = re.compile(rf"(?<![\w.])({_NUMBER})(?:\s*/\s*([-+−]?{_NUMBER}))?(?!\w)")
_CARDINALS = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split(),
        range(17),
        strict=True,
    )
)
_WORD = re.compile(r"\b(?:" + "|".join(_CARDINALS) + r")\b", re.I)
_LIST = re.compile(r"[\[(]([^()\[\]]{1,160})[\])]")
_LIST_VALUE = re.compile(rf"[-+−]?{_NUMBER}(?:\s*/\s*{_NUMBER})?")
_REFERENCE = re.compile(
    r"\b(?:slide|figure|table|page|lecture|chapter|section|stage|step)\s+\d+(?:\.\d+)*\b", re.I
)
_OPERATION = re.compile(
    r"(?:[\w)]\s*[+*/×÷^−]\s*[-+\w(]|[\w)]\s+-\s+[\w(])|"
    r"\b(?:mean|average|sum|total|combine[d]?|product|multiply|times|divide|difference|"
    r"subtract|add|round|pad[s]?|multiple of|per|ratio|normali[sz]e|percent|squared|half|twice)\b",
    re.I,
)
_NUMERIC_REQUEST = re.compile(
    r"\b(?:calculate|compute|evaluate|estimate|how many|how much|what value|numerical|as a fraction)\b|"
    r"\b(?:what|which)\s+(?:[\w-]+\s+){0,2}(?:value|prediction)\s+(?:maximi[sz]es|minimi[sz]es)\b",
    re.I,
)
_FRACTION_REQUEST = re.compile(r"\b(?:as a|as an exact|as a reduced|in) fraction\b", re.I)
_LABEL = re.compile(r"[\w][\w -]{0,47}", re.UNICODE)
_SHAPE_LABEL = re.compile(
    r"(?:(?:input|output|tensor|matrix|array|kernel|feature map)\s+)?"
    r"(?:shapes?|dimensions)(?:\s+(?:after|before|of|at|for)\b|\s*$)", re.I
)
_DATE = re.compile(
    r"\b(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4}|"
    r"(?:19|20)\d{2}\s*[-–—]\s*(?:(?:19|20)\d{2}|\d{2}))\b"
)
_ENDPOINT = rf"(?:[^\W\d_]\w{{0,24}}\s*=\s*)?[-+−]?{_NUMBER}(?:\s*/\s*{_NUMBER})?"
_TRANSITION = re.compile(rf"\bfrom\s+({_ENDPOINT})\s+to\s+({_ENDPOINT})(?!\w|\.\d)", re.I)
_CALENDAR_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_VARIABLE_RULE = re.compile(r"\b[\w]+\s*=\s*[^.,;?\n=]{0,140}?(?:[\w)]\s*[+*/×÷^−-]\s*[-+\w(])")
_RATE_RULE = re.compile(r"\b(?:times|per|each of|multiple of|divided by)\b", re.I)
_LIST_COMMAND = re.compile(
    r"\b(?:sum|total|mean|average|median|product|minimum|maximum|ratio)\s+(?:of\s+)?$", re.I
)
_MEASUREMENT = re.compile(rf"(?<!\w){_NUMBER}\s+(?!and\b|or\b|to\b|is\b|in\b)[^\W\d_]{{2,}}\b", re.I)


class ExercisePart(BaseModel):
    evidence_ids: list[int] = Field(
        max_length=16,
        description="Evidence for the method or factual claims. Empty for calculations entirely specified by the question.",
    )
    expression: str = Field(
        max_length=192,
        description="Arithmetic for local evaluation, using the original numerical operands, or an empty string.",
    )
    text: str = Field(
        description="Use a short verbatim question label or empty text for a calculation. Put explanations in separate sourced parts."
    )


class ExerciseReview(BaseModel):
    parts: list[ExercisePart] = Field(min_length=1, max_length=16)


INSTRUCTIONS = """
The exercise calculator evaluates expressions locally. For each requested numerical result, translate
the stated operation using the original operands, signs, units, grouping and normalizer. Distinguish
averaging a list of terms from normalizing by the sum of their weights. Substitute every intermediate
expression in full. Use +, -, *, /, **, sqrt, ceil, floor, abs, sum, mean, min or max; functions take
comma-separated arguments. Put no equals sign or predicted result in expression. You choose the
formula; the calculator only performs its arithmetic.
If the question supplies the rule and all data, use evidence_ids=[] with the calculation. If the
rule, measurement or factual claim comes from a source, cite the exact evidence IDs. For a calculation
leave text empty or copy a short label from the question. The application prints the equation and
its result. Put explanations or requested comparisons in separate parts with their sources. For
ordinary prose use an empty expression. A date or identifier is not a measured quantity. If a needed
rule or input is missing, return empty IDs, expression and
text for that part. The application displays an abstention."""


class BoundExercisePart(ExercisePart):
    expression: str = Field(
        max_length=192,
        description="An expression using the listed operand IDs and arithmetic operators, or empty for prose.",
    )
    output: Literal["measure", "count"] = Field(
        description="count for a nonnegative integer extent or a discrete number of items; measure for fractions, estimates, expectations and prose.",
    )


class BoundExerciseReview(BaseModel):
    parts: list[BoundExercisePart] = Field(min_length=1, max_length=16)


BOUND_INSTRUCTIONS = """
The exercise calculator evaluates expressions locally. Usable numbers in the question and sources
are tagged inline, for example 5{q1}. Use q1 for that exact signed value. e<E>_<k> and f<n>_<k>
identify values in a specific excerpt or figure reading. Use the bare identifiers, +, -, *, /, **, sqrt, ceil,
floor, abs, sum, mean, min or max; functions take comma-separated arguments. The only digits allowed
are 0 and 1, 100 for a percentage, and 2 or 3 as an exponent. The application substitutes the exact
signed value of each identifier.
Use the question's inputs for every quantity the question states. A source may supply a rule, a
constant or data the question omits; cite that excerpt and use its identifier. A worked example
illustrates the method; never substitute its inputs, counts or weights for the question's. Bind each
symbol to what it names: when the source defines a total as a prefix plus a variable, subtract the prefix
from the given total to obtain the variable before applying the source rule. Keep signs and units; convert units only with a cited factor.
Use count for a nonnegative integer count or grid extent. Means, rates, continuous lengths and expected counts can be fractional: use measure.
Put no equals sign or predicted result in expression. If the question supplies the rule and all
data, use evidence_ids=[]; otherwise cite the exact evidence IDs of the rule and every e or f value.
For a calculation leave text empty or copy a short label from the question. Put explanations in
separate parts with their sources. For ordinary prose use an empty expression. A date or identifier
is not a measured quantity. If a needed rule or input is missing, return empty IDs, expression and
text for that part. The application displays an abstention."""



def operand_table(question: str, context, excerpts) -> OperandTable:
    return OperandTable.build(question, context, excerpts, question_masks=(_DATE, _REFERENCE, _CALENDAR_YEAR),
                              source_masks=(_DATE, _REFERENCE))


def _operands(text: str) -> set[Fraction]:
    text = _REFERENCE.sub(" ", text)
    values = {Fraction(_CARDINALS[word[0].lower()]) for word in _WORD.finditer(text)}
    for match in _QUANTITY.finditer(text):
        parts = [v.replace("−", "-") for v in match.groups() if v]
        if any(len(v) > 48 or ("e" in v.lower() and abs(int(v.lower().split("e")[1])) > 100) for v in parts):
            continue
        terms = [Fraction(v) for v in parts]
        values.update(abs(v) for v in terms)
        if len(terms) == 2 and terms[1]:
            values.add(abs(terms[0] / terms[1]))
    for group in _LIST.finditer(text):
        items = [s.strip() for s in group[1].split(",")]
        if 2 <= len(items) <= 16 and all(_LIST_VALUE.fullmatch(item) for item in items):
            values.add(Fraction(len(items)))
    if "%" in text or re.search(r"\bpercent(?:age)?\b", text, re.I):
        values.add(Fraction(100))
    return values


def _supplied_operation(question: str) -> bool:
    # Named dates and slide/stage IDs can look numeric without providing the
    # quantities a factual lookup needs. Recognize positive evidence of a rule.
    question = _DATE.sub(" ", question)
    if standalone_arithmetic(question) is not None:
        return True
    data = _CALENDAR_YEAR.sub(" ", _REFERENCE.sub(" ", question))
    if _VARIABLE_RULE.search(_QUANTITY.sub("x", data)):
        return bool(_QUANTITY.search(data))
    if any(
        len(items := group[1].split(",")) >= 2
        and all(_LIST_VALUE.fullmatch(item.strip()) for item in items)
        and _LIST_COMMAND.search(data[: group.start()])
        for group in _LIST.finditer(data)
    ):
        return bool(_OPERATION.search(data))
    return bool(_RATE_RULE.search(data) and len(_MEASUREMENT.findall(data)) >= 2)


def transition_instructions(question: str) -> str:
    endpoints = _TRANSITION.search(question)
    if not endpoints:
        return ""
    return (
        f"The question specifies a change from {endpoints[1]} to {endpoints[2]}. "
        "Apply the source rule at each stated endpoint. A worked example in the sources may use "
        "different initial conditions. State which endpoint each result describes."
    )


def _named_parts(question: str):
    return [
        named
        for clause in re.split(r"(?<=[.?!])\s+", question)
        if (named := named_arithmetic(clause)) is not None and named.result is not None
    ]


def is_numerical_question(question: str) -> bool:
    data = _REFERENCE.sub(" ", _CALENDAR_YEAR.sub(" ", _DATE.sub(" ", question)))
    return bool(
        _supplied_operation(question)
        or _named_parts(question)
        or (_NUMERIC_REQUEST.search(question) and _QUANTITY.search(data))
    )


def _bound_result(part: BoundExercisePart, question: str, table: OperandTable,
                  as_fraction: bool) -> tuple[str, str] | None:
    resolved = table.resolve(part.expression, set(part.evidence_ids))
    if resolved is None:
        return None
    result = evaluate_exercise(resolved.expression, resolved.operands,
                               as_fraction=as_fraction, max_length=1024, max_nodes=384)
    if result is None:
        return None
    count = part.output == "count" or (
        any(eid in table.axes for eid in part.evidence_ids) and discrete_extent(question, part.text)
    )
    value = Fraction(result[1])
    if count and (value.denominator != 1 or value < 0):
        return None
    return result


def render_calculation(part: ExercisePart, question: str, evidence: list[str],
                       binding: OperandTable | None = None) -> str | None:
    # A scalar equation can give an extent, but cannot express a full shape.
    if _SHAPE_LABEL.match(part.text.strip()):
        return None
    specified = named_arithmetic(question)
    if specified is not None and specified.result is None:
        return None
    named_parts = _named_parts(question)
    explicit_rule = _supplied_operation(question)
    if not part.evidence_ids and not (explicit_rule or named_parts):
        return None
    as_fraction = bool(_FRACTION_REQUEST.search(question))
    if binding is not None:
        if not isinstance(part, BoundExercisePart):
            return None
        result = _bound_result(part, question, binding, as_fraction)
    else:
        givens = _operands(_DATE.sub(" ", question))
        if not evidence and not givens:
            return None
        operands = givens | {Fraction(0), Fraction(1), Fraction(2)}
        for passage in evidence:
            operands.update(_operands(passage))
        result = evaluate_exercise(part.expression, operands, as_fraction=as_fraction,
                                   givens=None if evidence else givens)
    if result is None:
        return None
    # The request itself determines the operation for simple named arithmetic.
    # An incorrectly proposed expression must never be presented as its answer.
    expression, value = result
    if specified is not None:
        if Fraction(value) != Fraction(specified.result):
            return None
        expression, value = specified.expression, specified.result
    elif not part.evidence_ids and not explicit_rule:
        matching = {
            named.expression: named.result for named in named_parts if Fraction(named.result) == Fraction(value)
        }
        if len(matching) != 1:
            return None
        expression, value = next(iter(matching.items()))
    label = part.text.strip()
    prefix = f"{label}: " if _LABEL.fullmatch(label) and len(label.split()) <= 6 and label in question else ""
    return f"{prefix}`{expression} = {value}`"
