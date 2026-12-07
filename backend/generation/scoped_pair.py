"""Resolve visual measurements to exactly two native pictures on a named slide."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

from PIL import ImageColor

from backend.generation.gallery_intent import _phrase, _title_words, _without_topic_reference
from backend.generation.panel_labels import caption_offsets, native_labels, valid_slide_box

_COLOR = re.compile(r"\b(?:colou?rs?|hues?|shades?|tints?)\b", re.I)
_LIGHT = re.compile(r"\b(?:bright(?:ness|er|est)?|dark(?:ness|er|est)?|light(?:ness|er|est)|dim(?:mer|mest)?|luminance|intensit(?:y|ies)|contrast)\b", re.I)
_SPACE = re.compile(r"\b(?:widths?|heights?|lengths?|distances?|diameters?|radius|radii|angles?|orientations?|directions?|positions?|gradients?|spacings?|scale bars?|coordinates?|sizes?|measurements?)\b", re.I)
_COUNT = re.compile(r"\b(?:how many|count(?: the)?|number of)\s+", re.I)
_VISIBLE = re.compile(r"\b(?:marks?|lines?|strokes?|outlines?|rings?|edges?|layers?|bands?|regions?|components?|sections?|segments?|shapes?|objects?|points?|peaks?|rows?|columns?|channels?|curves?|dots?|spots?|contours?|blocks?|bars?|arrows?|circles?|stripes?|shown|drawn|printed|visible|depicted)\b", re.I)
_ORDINAL = re.compile(r"\b(?:first|second|third|fourth|last|leftmost|rightmost|uppermost|lowermost)\b", re.I)
_READOUT = re.compile(r"\b(?:scale|ruler|pixels?|printed|annotated|labelled|labeled|tick marks?|readout|inscription|marked value)\b", re.I)
_EXTERNAL = re.compile(r"\b(?:focal length|wavelength|actual|real[- ]world|physical|manufactur\w*|mass|weight|provenance)\b", re.I)
_RELATION = re.compile(r"\b(?:which side|where|across|towards?|from (?:the )?(?:left|right|top|bottom))\b", re.I)
_CHANGE = re.compile(r"\b(?:chang\w*|mov\w*|shift\w*|varies|vary|transitions?)\b", re.I)
_QUERY = re.compile(r"\b(?:what|where|which|how|is|are|does|do|describe|compare|give|read|measure|count|identify|estimate|report|state|name)\b", re.I)
_CONCEPT = re.compile(r"\b(?:why|define|definition|purpose|formula|meaning|mean by|stand for|represent|symbolize)\b|\b(?:what|how)\b.{0,45}\b(?:mean|work)\b", re.I)
_SLIDE = re.compile(r"\bslide\s*#?\s*(\d+)\b", re.I)
_LECTURE = re.compile(r"\b(?:lecture|lec)\s*(\d+)\b", re.I)
_NUMBER = re.compile(r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|zero)\b", re.I)
_UNAVAILABLE = re.compile(r"\b(?:absent|unknown|unspecified|unreported|omitted|unavailable|not (?:given|shown|stated|reported|specified|provided|available))\b", re.I)
_HYPOTHETICAL = re.compile(r"\b(?:if|whether|could|might|maybe|possibly|not|never)\b|n['’]t\b", re.I)
_WORDS = re.compile(r"[^\W_]+")
_GENERIC = frozenset(
    "a an and are as at between both by can color colour compare compared comparing could count describe "
    "do does each figure for from give has how image in inside is it its look looks many marked me not "
    "number of on or original picture please printed relative roughly see seen shown slide tell that the "
    "their there these this to visually visible versus vs what where which with you appears approximately "
    "approximate apparent".split()
)


@dataclass(frozen=True)
class ScopedPair:
    scope: tuple[str, int] | None
    inspect: bool


def _external_only(query):
    return bool(_EXTERNAL.search(query) and not _READOUT.search(query)
                and not any(p.search(query) for p in (_COLOR, _LIGHT, _COUNT)))


def _properties(query):
    kinds = []
    for pattern in (_COLOR, _LIGHT, _SPACE):
        if match := pattern.search(query):
            kinds.append((pattern, match))
    if (match := _COUNT.search(query)) and _VISIBLE.search(query[match.end():]):
        kinds.append((_COUNT, match))
    if (match := _ORDINAL.search(query)) and _VISIBLE.search(query):
        kinds.append((_ORDINAL, match))
    if (match := _RELATION.search(query)) and _CHANGE.search(query):
        kinds.append((_RELATION, match))
    return kinds


def _tokens(text):
    return {word.removesuffix("s") for word in _WORDS.findall(text.casefold()) if word not in _GENERIC}


def _stated(query, named, chunks):
    # A claim must bind the requested property to the subject in the same declarative clause.
    # Require every requested property. When the language cannot establish that, inspect the originals.
    requirements = []
    for clause in re.split(r"[?;!]|\band\s+(?=(?:what|how|which|where)\b)", query, flags=re.I):
        for kind, match in _properties(clause):
            target = _tokens(clause[:match.start()] + " " + clause[match.end():])
            requirements.append((kind, match[0].strip(), target))
    lines = [
        line.strip() for chunk in chunks
        if chunk.metadata.get("content_kind") in {"notes", "slide_text"}
        for line in re.split(r"[\n;]|(?<=[.!])\s+|\b(?:while|whereas|but)\b", chunk.text.casefold())
        if "?" not in line
    ]
    return bool(requirements) and all(
        any(_claim(line, kind, field, subject, named) for line in lines)
        for kind, field, subject in requirements
    )


def _claim(line, kind, field, subject, named):
    if not subject and not named:
        return False
    if not subject <= _tokens(line) or not all(re.search(_phrase(name), line) for name in named):
        return False
    if _UNAVAILABLE.search(line) and kind.search(line):
        return True
    if _HYPOTHETICAL.search(line):
        return False
    entities = subject | {word for name in named for word in _tokens(name)}
    if not entities:
        return False
    entity = r"(?<!\w)(?:" + "|".join(map(re.escape, entities)) + r")s?\b"
    copula = r"\s*(?:is|are|was|were|appears?|looks?|measures?|[:=])\s+"
    if kind is _COLOR:
        for color in _tokens(line).intersection(ImageColor.colormap):
            hue = _phrase(color)
            if re.search(entity + copula + r"(?:an? |mostly |colored |coloured )?" + hue, line) or re.search(hue + r"[- ]+" + entity, line):
                return True
        return False
    if kind is _COUNT:
        return bool(re.search(_NUMBER.pattern + r"\s+(?:(?:separate|distinct|visible|concentric)\s+)?" + entity, line, re.I)
                    or re.search(r"(?:number of |count of )" + entity + copula + _NUMBER.pattern, line, re.I))
    if kind is _LIGHT:
        return bool(re.search(entity + copula + r"(?:much |mostly |slightly )?" + _LIGHT.pattern, line, re.I))
    if kind is _SPACE:
        return bool(re.search(_phrase(field) + copula + _NUMBER.pattern, line, re.I))
    return False


def source_scoped_pair(question, chunks):
    inquiry = question[:2000]
    if not _QUERY.search(inquiry) or _CONCEPT.search(inquiry) or not (_properties(inquiry) or _external_only(inquiry)):
        return None
    slide_refs = _SLIDE.findall(inquiry)
    lectures = _LECTURE.findall(inquiry.replace("_", " "))
    if len(slide_refs) > 1 or len(lectures) > 1:
        return None
    slides = defaultdict(list)
    for chunk in chunks:
        meta = chunk.metadata
        slide = meta.get("slide_number")
        deck = str(meta.get("original_filename", "")).replace("_", " ")
        if (type(slide) is int and chunk.modality == "office" and deck.lower().endswith(".pptx")
                and (not slide_refs or int(slide_refs[0]) == slide)
                and (not lectures or _LECTURE.findall(deck) == lectures)):
            slides[chunk.source_id, slide].append(chunk)
    matches = {}
    for key, members in slides.items():
        pics = [c for c in members if c.metadata.get("content_kind") == "picture" and not c.hidden_picture]
        if len(pics) != 2 or not all(valid_slide_box(p.metadata.get("picture_box")) for p in pics):
            continue
        bodies = [c for c in members if c.metadata.get("content_kind") == "slide_text"]
        if not bodies:
            continue
        title = str(bodies[0].metadata.get("slide_title") or "").strip()
        remainder = _without_topic_reference(inquiry, title)
        title_match = remainder != inquiry and bool(_title_words(title))
        shared = _title_words(inquiry) & _title_words(title)
        named = set()
        for body in bodies:
            for text, _ in native_labels(body):
                if text == title or not caption_offsets(body.text, text):
                    continue
                if len(text) == 1:
                    referenced = re.search(r'["“‘\']' + re.escape(text) + r'["”’\']', inquiry)
                else:
                    referenced = re.search(_phrase(text), inquiry, re.I)
                if referenced:
                    named.add(text)
        # Topic overlap helps rank a named source. It cannot identify one on its own.
        pointed_label = any(
            re.search(r"""(?:["“‘']|\b(?:in|on|under|above|below|labelled|labeled|called)\s+)""" + _phrase(label),
                      inquiry, re.I)
            for label in named
        )
        if not (slide_refs or title_match or len(named) >= 2 or pointed_label):
            continue
        score = (bool(slide_refs), title_match, len(named), len(shared))
        for name in named:
            remainder = re.sub(_phrase(name), " ", remainder, flags=re.I)
        remainder = _LECTURE.sub("", _SLIDE.sub("", remainder))
        matches[key] = score, remainder, named, members
    if not matches:
        return None
    best = max(value[0] for value in matches.values())
    winners = [(key, q, named, members) for key, (score, q, named, members) in matches.items() if score == best]
    if len(winners) != 1:
        return ScopedPair(None, False)
    key, q, named, members = winners[0]
    if _external_only(q):
        return ScopedPair(key, False)
    if not _properties(q):
        return None
    return ScopedPair(key, not _stated(q, named, members))
