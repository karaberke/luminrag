"""Show two source-specific grids when an unlocated count question fits both."""

from __future__ import annotations

import re
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

_COUNT = re.compile(r"\b(?:how many|number of|count)\b", re.I)
_SCOPED = re.compile(r"\b(?:slide|page|lecture|deck)\s*(?:number|no\.)?\s*#?\s*\d+\b|\.pptx\b", re.I)
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9-]+")
_GENERIC = frozenset(
    "figure figures image images picture pictures original different generated example examples column columns row rows number count which contains slide slides many shown display displayed".split()
)


def _words(s):
    return {
        word.casefold()[:6] for word in _WORD.findall(s) if len(word) >= 5 and word.casefold() not in _GENERIC
    }


def _band_dividers(band):
    height, width = band.shape
    if not height:
        return []
    white = (band >= 220).mean(axis=0) >= 0.90
    ink = np.flatnonzero(~white)
    if not len(ink) or ink[0] > 0.05 * width or ink[-1] < 0.95 * width:
        return []
    edges = np.flatnonzero(np.diff(np.r_[False, white, False])).reshape(-1, 2)
    mid = [
        (a + b) / 2 for a, b in edges if b - a <= 0.045 * width and 0.04 * width < (a + b) / 2 < 0.96 * width
    ]
    gaps = np.diff([ink[0], *mid, ink[-1] + 1])
    if not 3 <= len(gaps) <= 16 or np.any(abs(gaps - np.median(gaps)) > max(2, 0.1 * np.median(gaps))):
        return []
    return [100 * x / width for x in mid]


def _grid(path: Path):
    try:
        with Image.open(path, formats=["JPEG"]) as im:
            if min(im.size) < 64 or max(im.size) > 1440:
                return []
            with im.convert("L") as gray:
                data = np.asarray(gray)
                height = im.height
                measurements = []
                for start in (0.20, 0.40, 0.60, 0.80):
                    run = _band_dividers(data[round(start * height) : round((start + 0.14) * height)])
                    if run:
                        measurements.append(run)
    except (OSError, ValueError, Image.DecompressionBombError):
        return []
    # Distinct, widely separated horizontal bands must agree on every divider.
    for i, run in enumerate(measurements):
        choices = [
            r
            for r in measurements[i:]
            if len(run) == len(r) and max(abs(x - y) for x, y in zip(r, run)) < 1.5
        ]
        if len(choices) >= 2:
            return [round(float(median(xs)), 1) for xs in zip(*choices)]
    return []


def comparable_grids(question, context, ranked, owners, locate):
    if not _COUNT.search(question) or _SCOPED.search(question):
        return []
    # A literal distinctive model/entity named by the question must appear in printed headings on both slides.
    entities = {w.casefold() for w in _WORD.findall(question) if sum(c.isupper() for c in w) >= 2}
    subject = _words(question) - {w[:6] for w in entities}
    if not entities or not subject:
        return []
    matches = []
    for path, (key, _, _) in ranked[:8]:
        number = owners.get(key)
        if not number:
            continue
        loc = locate(context, number)
        if not loc.get("image_box_pct"):
            continue
        printed = " ".join(label["text"] for label in loc.get("slide_text_boxes", []))
        words = {word.casefold() for word in _WORD.findall(printed)}
        anchors = entities & words
        topics = subject & _words(printed)
        if not anchors or not topics:
            continue
        dividers = _grid(path)
        if dividers:
            matches.append((path, loc, key[:2], anchors, topics, dividers))
    # Preserve ordinary behavior if the question fits more than two possible originals, or just one slide.
    if len(matches) != 2:
        return []
    (a, b) = matches
    if a[2] == b[2] or not a[3] & b[3] or not a[4] & b[4] or a[0] == b[0]:
        return []
    for _, loc, _, _, _, positions in matches:
        loc["measured_vertical_gutters_pct"] = positions
    return [(path, loc) for path, loc, *_ in matches]
