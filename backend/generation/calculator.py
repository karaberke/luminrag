"""Bounded exact arithmetic for standalone questions and optional exercise review."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, gcd, isqrt, prod
import operator
import re

_PREFIX = re.compile(r"^(?:calculate|compute|evaluate|what is|what's)[ \t]+", re.I)
_SYMBOLS = str.maketrans({"−": "-", "×": "*", "÷": "/", "^": "**"})
_CHARS = re.compile(r"[0-9eEsqrt.+*/() \t-]+")
_LITERAL = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]{1,3}))?")
_DATE_OR_PHONE = re.compile(
    r"[0-9]{4}([/-])[0-9]{1,2}\1[0-9]{1,2}|[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}|[0-9]{3}-[0-9]{3}-[0-9]{4}"
)
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _value(node: ast.expr, expression: str, *, operands: set[Fraction] | None = None) -> Fraction:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(expression, node)
        match = _LITERAL.fullmatch(literal) if literal else None
        if not match or abs(int(match[1] or 0)) > 100:
            raise ValueError
        # Parse directly from source. Python's parsed float has already rounded.
        result = Fraction(literal)
        if operands is not None and abs(result) not in operands:
            raise ValueError
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _value(node.operand, expression, operands=operands)
        result = -value if isinstance(node.op, ast.USub) else value
    elif isinstance(node, ast.BinOp):
        left = _value(node.left, expression, operands=operands)
        right = _value(node.right, expression, operands=operands)
        operation = _BINARY.get(type(node.op))
        if operation:
            result = operation(left, right)
        elif (isinstance(node.op, ast.Pow) and right.denominator == 1 and abs(right) <= 32
              and (left or right > 0)):
            result = left ** right.numerator
        else:
            raise ValueError
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt"
          and not node.keywords and len(node.args) == 1):
        value = _value(node.args[0], expression, operands=operands)
        n, d = isqrt(value.numerator), isqrt(value.denominator)
        if n * n != value.numerator or d * d != value.denominator:
            raise ValueError
        result = Fraction(n, d)
    elif (operands is not None and isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and not node.keywords and 1 <= len(node.args) <= 16):
        args = [_value(arg, expression, operands=operands) for arg in node.args]
        name = node.func.id
        if name in ("sum", "mean"):
            result = sum(args, Fraction())
            if name == "mean":
                result /= len(args)
        elif name in ("min", "max"):
            result = min(args) if name == "min" else max(args)
        elif name in ("ceil", "floor", "abs") and len(args) == 1:
            result = Fraction({"ceil": ceil, "floor": floor, "abs": abs}[name](args[0]))
        else:
            raise ValueError
    else:
        raise ValueError
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 512:
        raise ValueError
    return result


def _display(result: Fraction) -> str:
    if result.denominator == 1:
        return str(result.numerator)
    # Emit a decimal only if the reduced denominator divides a power of ten.
    # Use the exact fraction for repeating decimals or unwieldy expansions.
    divisor = result.denominator
    places = 0
    while divisor > 1 and places < 32:
        factor = gcd(divisor, 10)
        if factor == 1:
            break
        divisor //= factor
        places += 1
    if divisor != 1:
        return str(result)
    digits = str(abs(result.numerator) * 10 ** places // result.denominator).zfill(places + 1)
    return ("-" if result < 0 else "") + digits[:-places] + "." + digits[-places:]


_PAIR_LITERAL = r"[-+−]?(?:\d{1,24}(?:\.\d{1,16})?|\.\d{1,16})(?:\s*/\s*\d{1,24})?"
_NAMED_PAIR = re.compile(
    rf"(?:(?:what is|what's|calculate|compute|find|give|evaluate)\s+)?(?:the\s+)?"
    rf"(?:pair\s+)?(?P<op>total|sum|mean|average|product|ratio|difference)\s+(?P<prep>of|between)\s+"
    rf"(?P<a>{_PAIR_LITERAL})\s+(?:and|to)\s+(?P<b>{_PAIR_LITERAL})"
    rf"(?P<fraction>\s+as (?:a|an exact|a reduced) fraction)?[?.!]?", re.I,
)


_NAMED_LIST = re.compile(
    r"(?:(?:what is|what's|calculate|compute|find|give|evaluate)\s+)?(?:the\s+)?"
    r"(?P<op>total|sum|mean|average|median|product|minimum|maximum)\s+of\s+"
    r"(?:\((?P<round>[^()]{1,150})\)|\[(?P<square>[^\[\]]{1,150})\])"
    r"(?P<fraction>\s+as (?:a|an exact|a reduced) fraction)?[?.!]?", re.I,
)


@dataclass(frozen=True)
class NamedArithmetic:
    result: str | None
    expression: str = ""


def parse_quantity(literal: str) -> Fraction:
    """Read a signed decimal or ratio after the caller has validated its syntax."""
    numerator, slash, denominator = literal.replace("−", "-").partition("/")
    value = Fraction(numerator)
    return value / Fraction(denominator) if slash else value


def named_arithmetic(question: str) -> NamedArithmetic | None:
    """Parse only a complete named operation over explicit literal quantities."""
    if len(question) > 192:
        return None
    question = question.strip()
    pair = _NAMED_PAIR.fullmatch(question)
    series = _NAMED_LIST.fullmatch(question) if pair is None else None
    match = pair or series
    if match is None:
        return None
    raw = [pair["a"], pair["b"]] if pair else (series["round"] or series["square"]).split(",")
    if not 2 <= len(raw) <= 16 or not all(re.fullmatch(_PAIR_LITERAL, item.strip()) for item in raw):
        return NamedArithmetic(None)
    try:
        values = [parse_quantity(item) for item in raw]
        name = match["op"].lower()
        args = [str(v) for v in values]
        expression = f"{name}({', '.join(args)})"
        if name in {"sum", "total", "mean", "average"}:
            value = sum(values, Fraction())
            if name in {"mean", "average"}:
                value /= len(values)
                expression = f"mean({', '.join(args)})"
            else:
                expression = "+".join(args)
        elif name == "product":
            value = prod(values)
        elif name == "median":
            ordered = sorted(values)
            value = (ordered[(len(values) - 1) // 2] + ordered[len(values) // 2]) / 2
        elif name in {"minimum", "maximum"}:
            value = min(values) if name == "minimum" else max(values)
        elif name == "difference":
            if match["prep"].lower() != "between":
                return NamedArithmetic(None)
            value = abs(values[0] - values[1])
            expression = f"abs(({args[0]})-({args[1]}))"
        else:
            value = values[0] / values[1]
            expression = f"{args[0]}/{args[1]}" if values[1].denominator == 1 else f"({args[0]})/({args[1]})"
    except (ZeroDivisionError, ValueError):
        return NamedArithmetic(None)
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > 512:
        return NamedArithmetic(None)
    return NamedArithmetic(str(value) if match["fraction"] else _display(value), expression)


def standalone_arithmetic(question: str) -> str | None:
    """Return an exact answer, or leave an unsupported or contextual query to the reader."""
    if len(question) > 192:
        return None
    named = named_arithmetic(question)
    if named is not None:
        return named.result
    expression = _PREFIX.sub("", question.strip(), count=1).removesuffix("?").strip().translate(_SYMBOLS)
    if not 0 < len(expression) <= 160 or not _CHARS.fullmatch(expression):
        return None
    # Dates and phone numbers can also parse as successive arithmetic operations.
    if _DATE_OR_PHONE.fullmatch(expression):
        return None
    try:
        node = ast.parse(expression, mode="eval").body
        nodes = list(ast.walk(node))
        if len(nodes) > 64 or not any(isinstance(item, (ast.BinOp, ast.Call)) for item in nodes):
            return None
        return _display(_value(node, expression))
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def evaluate_exercise(expression: str, operands: set[Fraction], *, as_fraction: bool = False,
                      givens: set[Fraction] | None = None, max_length: int = 192,
                      max_nodes: int = 96) -> tuple[str, str] | None:
    """Evaluate an exercise tool request using the literals available to this part.

    Larger limits are only for expressions whose identifiers were already validated
    and replaced by exact parenthesized values.
    """
    expression = expression.strip().translate(_SYMBOLS)
    if (not 0 < len(expression) <= max_length or not re.fullmatch(r"[a-zA-Z0-9.,+*/() \t-]+", expression)
            or _DATE_OR_PHONE.fullmatch(expression)):
        return None
    try:
        node = ast.parse(expression, mode="eval").body
        nodes = list(ast.walk(node))
        if len(nodes) > max_nodes or not any(isinstance(item, (ast.BinOp, ast.Call)) for item in nodes):
            return None
        result = _value(node, expression, operands=operands)
        if givens is not None and not any(
            abs(Fraction(ast.get_source_segment(expression, item))) in givens
            for item in nodes if isinstance(item, ast.Constant)
        ):
            return None
        return expression, str(result) if as_fraction else _display(result)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None
