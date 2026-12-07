"""Recover offset and stride conventions from paired shape signatures in a single excerpt."""

from __future__ import annotations

from dataclasses import dataclass
import re

_SIGNATURE = re.compile(r"\[([^\[\]\n]{3,96})\]")
_NAME = r"[A-Za-z][A-Za-z0-9_]{0,15}"
_INT = r"[1-9][0-9]{0,3}"
_AXIS = re.compile(rf"(?:(?P<prefix>{_INT})\+)?(?P<name>{_NAME})(?:/(?P<divisor>{_INT}))?(?P<suffix>[+-]{_INT})?")
_AXIS_REQUEST = re.compile(r"\b(?:shapes?|dimensions?|axes|axis|grids?|tensors?)\b", re.I)
_DISCRETE_CONTEXT = re.compile(r"\b(?:grid|tensor|array|shape|pixel|voxel)s?\b", re.I)
_MEASURE = re.compile(r"\b(?:mean|average|expected|ratio|rate|duration|physical|metres?|meters?|seconds?|inches|cm|mm)\b", re.I)
_EXTENT_LABEL = re.compile(
    r"(?:(?:number of|total|input|output|compressed|latent|grid|tensor|array|spatial|temporal)\s+)*"
    r"(?:width|height|depth|time|length|positions?|elements?|pixels?|voxels?|cells?|size|axis\s+\d+)", re.I
)


def discrete_extent(question: str, label: str) -> bool:
    return bool(_DISCRETE_CONTEXT.search(question) and not _MEASURE.search(question)
                and _EXTENT_LABEL.fullmatch(label.strip()))


@dataclass(frozen=True)
class Axis:
    name: str
    offset: int
    divisor: int

    @classmethod
    def parse(cls, text: str) -> Axis | None:
        m = _AXIS.fullmatch(text)
        if m is None or (m["prefix"] and m["suffix"]):
            return None
        return cls(m["name"], int(m["prefix"] or m["suffix"] or 0), int(m["divisor"] or 1))

    def output(self, variable: str) -> str:
        fraction = variable if self.divisor == 1 else f"{variable}/{self.divisor}"
        if self.offset > 0:
            return f"{self.offset}+{fraction}"
        return f"{fraction}{self.offset}" if self.offset else fraction


@dataclass(frozen=True)
class AxisConvention:
    axes: tuple[tuple[int, Axis, Axis], ...]

    def prompt(self, eid: int) -> str:
        entries = []
        for index, source, target in self.axes:
            def residual(offset):
                return f"(size{'-' if offset > 0 else '+'}{abs(offset)})" if offset else "size"
            forward = target.output(residual(source.offset))
            back = residual(target.offset)
            if target.divisor != 1:
                back += f"*{target.divisor}"
            entries.append(f"axis {index}: {source.output(source.name)} -> {target.output(target.name)}: "
                           f"{forward}; reverse: {source.output(back)}")
        return f"E{eid}: " + "; ".join(entries)

    def constants(self, operation: str) -> set[int]:
        if operation in ("/", "*"):
            return {target.divisor for _, _, target in self.axes}
        if operation in ("+", "-"):
            return {abs(axis.offset) for _, source, target in self.axes for axis in (source, target)}
        return set()


def from_excerpt(question: str, excerpt: str) -> AxisConvention | None:
    if "[" not in excerpt or not _AXIS_REQUEST.search(question):
        return None
    signatures = []
    for text in _SIGNATURE.findall(excerpt):
        fields = tuple(piece.strip().replace(" ", "") for piece in text.split(","))
        if not 2 <= len(fields) <= 8 or fields in signatures:
            continue
        if all(part.isdecimal() or _AXIS.fullmatch(part) for part in fields):
            signatures.append(fields)
            if len(signatures) > 4:
                return None
    possibilities = set()
    for raw_input in signatures:
        inputs = [Axis.parse(field) for field in raw_input]
        if any(axis and axis.divisor != 1 for axis in inputs):
            continue
        for raw_output in signatures:
            if raw_input == raw_output or len(raw_input) != len(raw_output):
                continue
            outputs = [Axis.parse(field) for field in raw_output]
            pairs = tuple((i, src, out) for i, (src, out) in enumerate(zip(inputs, outputs), 1)
                          if src and out and src.name == out.name)
            if any(src and out and src.name != out.name for src, out in zip(inputs, outputs)):
                continue
            if any(src.offset and out.divisor > 1 for _, src, out in pairs):
                possibilities.add(AxisConvention(pairs))
    return next(iter(possibilities)) if len(possibilities) == 1 else None
