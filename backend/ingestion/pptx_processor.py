"""Read PowerPoint evidence directly from the parts used by each slide."""
from __future__ import annotations

import posixpath
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from xml.etree.ElementTree import Element, ParseError

from defusedxml.ElementTree import fromstring
from defusedxml.common import DefusedXmlException

from backend.ingestion.pptx_symbol_fonts import FONT_TRANSLATIONS
from backend.schemas import Chunk
from backend.utils.chunking import _split_section
from backend.utils.ingestion_limits import MAX_DOCUMENT_ASSET_BYTES
from backend.utils.paths import processed_data_dir
from backend.utils.processes import MAX_DOCUMENT_TEXT_BYTES, publish_parser_assets, run_parser

NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "dgm": "http://schemas.openxmlformats.org/drawingml/2006/diagram",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "svg": "http://schemas.microsoft.com/office/drawing/2016/SVG/main",
}
STRICT_ROOT = "http://purl.oclc.org/ooxml/"
STRICT_NAMESPACES = {
    uri.replace("http://schemas.openxmlformats.org/", STRICT_ROOT).replace("/2006/", "/"): uri
    for prefix, uri in NS.items() if prefix in {"p", "a", "r", "m", "c", "dgm"}
}
R = "{" + NS["r"] + "}"
M = "{" + NS["m"] + "}"
A = "{" + NS["a"] + "}"
P = "{" + NS["p"] + "}"
MC = "{" + NS["mc"] + "}"
_FONT_GLYPH = re.compile("[\uf020-\uf0ff]")


def _transitional_name(name: str) -> str:
    namespace, separator, local = name.removeprefix("{").partition("}")
    if separator and namespace in STRICT_NAMESPACES:
        return f"{{{STRICT_NAMESPACES[namespace]}}}{local}"
    return name


class PresentationParts:
    """Bound reads of referenced XML. Audio/video and embedded programs stay archived."""

    def __init__(self, archive: zipfile.ZipFile):
        from backend.ingestion.office_processor import MAX_ARCHIVE_MEMBERS
        self.archive = archive
        self.xml_bytes = 0
        entries = archive.infolist()
        if len(entries) > MAX_ARCHIVE_MEMBERS:
            raise ValueError("Expanded document exceeds the processing limit.")
        self.names = set()
        for entry in entries:
            path = PurePosixPath(entry.filename)
            if (entry.filename in self.names or path.is_absolute() or ".." in path.parts
                    or "\\" in entry.orig_filename or "\x00" in entry.orig_filename):
                raise ValueError("Document contains an unsafe or duplicate archive path.")
            self.names.add(entry.filename)

    def xml(self, part: str) -> Element:
        from backend.ingestion.office_processor import MAX_EXPANDED_BYTES, MAX_XML_BYTES
        if part not in self.names:
            raise ValueError("A referenced PowerPoint part is missing.")
        size = self.archive.getinfo(part).file_size
        self.xml_bytes += size
        if size > MAX_XML_BYTES or self.xml_bytes > MAX_EXPANDED_BYTES:
            raise ValueError("Expanded PowerPoint XML exceeds the processing limit.")
        try:
            root = fromstring(self.archive.read(part), forbid_dtd=True)
        except (DefusedXmlException, ParseError) as exc:
            raise ValueError("Unsafe or malformed document XML.") from exc
        if root.tag.startswith("{" + STRICT_ROOT):
            for element in root.iter():
                element.tag = _transitional_name(element.tag)
                for key in tuple(element.attrib):
                    standard = _transitional_name(key)
                    if key != standard:
                        element.set(standard, element.attrib.pop(key))
        return root

    def relationships(self, part: str) -> dict[str, tuple[str, str]]:
        parent, filename = posixpath.split(part)
        rels = posixpath.join(parent, "_rels", filename + ".rels")
        if rels not in self.names:
            return {}
        result = {}
        for rel in self.xml(rels):
            if rel.get("TargetMode") == "External":
                continue
            target = rel.get("Target", "")
            uri = urlsplit(target)
            if not target or uri.scheme or uri.netloc or "\\" in target or "\x00" in target:
                continue
            path = posixpath.normpath(posixpath.join(parent, uri.path)).lstrip("/")
            if path not in self.names:
                path = posixpath.normpath(posixpath.join(parent, unquote(uri.path))).lstrip("/")
            if path == ".." or path.startswith("../"):
                raise ValueError("PowerPoint relationship escapes its archive.")
            result[rel.get("Id")] = (rel.get("Type", "").rsplit("/", 1)[-1], path)
        return result


def _related(rels: dict, relationship: str | None, kind: str) -> str | None:
    target = rels.get(relationship)
    return target[1] if target and target[0] == kind else None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _math(node: Element) -> str:
    """Render Office Math syntax whose structure isn't carried in its text runs."""
    kind = _local(node.tag)
    if node.tag == M + "t":
        return node.text or ""
    if not node.tag.startswith(M) or kind.endswith("Pr"):
        return ""

    def arg(key):
        child = node.find(M + key)
        return _math(child) if child is not None else ""

    def prop(key, default):
        child = node.find(f"./m:{kind}Pr/m:{key}", NS)
        return child.get(M + "val", default) if child is not None else default

    if kind in {"sSub", "sSup", "sSubSup", "sPre", "nary"}:
        base = prop("chr", "∫") if kind == "nary" else arg("e")
        suffix = "".join(symbol + "{" + value + "}" for symbol, value in (("_", arg("sub")), ("^", arg("sup"))) if value)
        if kind == "sPre":
            return suffix + base
        return base + suffix + (arg("e") if kind == "nary" else "")
    if kind == "f":
        return "(" + arg("num") + ")/(" + arg("den") + ")"
    if kind == "d":
        return prop("begChr", "(") + prop("sepChr", "|").join(_math(e) for e in node.findall("m:e", NS)) + prop("endChr", ")")
    if kind == "rad":
        degree = arg("deg")
        return (f"root[{degree}]" if degree else "√") + "(" + arg("e") + ")"
    if kind == "acc":
        return arg("e") + prop("chr", "\u0302")
    if kind == "m":
        # Its enclosing delimiter carries any visible brackets.
        return "; ".join(", ".join(_math(e) for e in row.findall("m:e", NS)) for row in node.findall("m:mr", NS))
    if kind in {"limLow", "limUpp"}:
        return arg("e") + ("_{" if kind == "limLow" else "^{") + arg("lim") + "}"
    return "".join(_math(child) for child in node)


def _paragraph(p: Element) -> str:
    def inline(node):
        if node.tag in (A + "r", A + "fld"):
            text = node.findtext("a:t", "", NS)
            if _FONT_GLYPH.search(text):
                # Resolve glyphs only with a named font. A custom font can assign
                # a completely different meaning to the same private-use byte.
                for path in ("a:rPr/a:sym", "a:rPr/a:latin"):
                    font = node.find(path, NS)
                    if font is not None:
                        table = FONT_TRANSLATIONS.get(font.get("typeface", "").casefold())
                        if table:
                            return text.translate(table)
                        if path.endswith("sym"):
                            return text
                default_font = p.find("a:pPr/a:defRPr/a:sym", NS)
                if default_font is not None:
                    return text.translate(FONT_TRANSLATIONS.get(default_font.get("typeface", "").casefold(), {}))
            return text
        if node.tag == A + "t":
            return node.text or ""
        if node.tag == A + "br":
            return "\n"
        if node.tag == M + "oMath":
            return _math(node)
        if node.tag == MC + "AlternateContent":
            branch = node.find("mc:Choice", NS)
            if branch is None:
                branch = node.find("mc:Fallback", NS)
            return inline(branch) if branch is not None else ""
        return "".join(inline(child) for child in node)
    return inline(p).strip()


def _body_text(body: Element | None) -> str:
    return "\n".join(filter(None, (_paragraph(p) for p in body.findall("a:p", NS)))) if body is not None else ""


def _position(shape: Element) -> tuple[int, int]:
    offset = shape.find("./p:spPr/a:xfrm/a:off", NS)
    if offset is None:
        offset = shape.find("./p:xfrm/a:off", NS)
    if offset is None:
        offset = shape.find("./p:grpSpPr/a:xfrm/a:off", NS)
    if offset is None and shape.tag == MC + "AlternateContent":
        child = shape.find("./mc:Choice/*", NS)
        return _position(child) if child is not None else (0, 0)
    return (int(offset.get("y", "0")), int(offset.get("x", "0"))) if offset is not None else (0, 0)


def _hidden(shape: Element, properties: str) -> bool:
    props = shape.find(properties, NS)
    return props is not None and props.get("hidden") in {"1", "true"}


def _shapes(tree: Element, hidden_group: bool = False):
    for shape in sorted(tree, key=_position):
        if shape.tag == P + "grpSp":
            yield from _shapes(shape, hidden_group or _hidden(shape, "p:nvGrpSpPr/p:cNvPr"))
        elif shape.tag == MC + "AlternateContent":
            branch = shape.find("./mc:Choice", NS)
            if branch is None:
                branch = shape.find("./mc:Fallback", NS)
            if branch is not None:
                yield from _shapes(branch, hidden_group)
        else:
            yield shape, hidden_group


def _chart_lines(chart: Element) -> list[str]:
    lines = []
    title = chart.find(".//c:chart/c:title", NS)
    if title is not None:
        lines.append(" ".join(filter(None, (_paragraph(p) for p in title.findall(".//a:p", NS)))))
    for series in chart.findall(".//c:plotArea/*/c:ser", NS):
        label = series.findtext("c:tx//c:v", "", NS)
        axes = []
        for alternatives in (("cat", "xVal"), ("val", "yVal"), ("bubbleSize",)):
            points = {}
            for key in alternatives:
                for point in series.findall("./c:" + key + "//c:pt", NS):
                    value = point.findtext("c:v", "", NS)
                    points[point.get("idx", str(len(points)))] = value
            if points:
                axes.append(points)
        if axes:
            lines.append(label or "Series")
            keys = dict.fromkeys(idx for points in axes for idx in points)
            lines.extend(" | ".join(points.get(idx, "") for points in axes) for idx in keys)
    return [line for line in lines if line]


def _picture(pic: Element, rels: dict, shape_id: str) -> dict:
    props = pic.find("p:nvPicPr/p:cNvPr", NS)
    blip = pic.find("p:blipFill/a:blip", NS)
    svg = pic.find(".//svg:svgBlip", NS)
    picture = {
        "shape_id": shape_id or (props.get("id", "") if props is not None else ""),
        "target": _related(rels, blip.get(R + "embed") if blip is not None else None, "image"),
        "svg_target": _related(rels, svg.get(R + "embed") if svg is not None else None, "image"),
        "description": props.get("descr", "") if props is not None else "",
        "title": props.get("title", "") if props is not None else "",
        "name": props.get("name", "") if props is not None else "",
    }
    rect = pic.find("p:blipFill/a:srcRect", NS)
    if rect is not None:
        values = [rect.get(side, "0") for side in ("l", "t", "r", "b")]
        crop = tuple(round(float(value[:-1]) * 1000) if value.endswith("%") else int(value) for value in values)
        if any(crop):
            picture["crop"] = crop
    transform = pic.find("p:spPr/a:xfrm", NS)
    if transform is not None:
        if rotation := int(transform.get("rot", "0")):
            picture["rotation"] = rotation
        for key, attr in (("flip_h", "flipH"), ("flip_v", "flipV")):
            if transform.get(attr) in {"1", "true"}:
                picture[key] = True
    return picture


def _dimensions(element, x_key: str, y_key: str) -> tuple[int, int] | None:
    if element is None:
        return None
    try:
        x, y = int(element.get(x_key, "")), int(element.get(y_key, ""))
    except ValueError:
        return None
    return (x, y) if 0 <= x <= 2**31 - 1 and 0 <= y <= 2**31 - 1 else None


def _box(shape: Element, size: tuple[int, int] | None) -> list[float] | None:
    if not size or not all(size):
        return None
    transform = shape.find("p:spPr/a:xfrm", NS)
    if transform is None or transform.get("rot", "0") != "0":
        return None
    pos = _dimensions(transform.find("a:off", NS), "x", "y")
    extent = _dimensions(transform.find("a:ext", NS), "cx", "cy")
    if pos is None or extent is None or not all(extent) or any(p + e > s for p, e, s in zip(pos, extent, size)):
        return None
    return [round(100 * value / dimension, 1) for value, dimension in zip(pos + extent, size * 2)]


def _slide(parts: PresentationParts, part: str, visuals, size=None) -> tuple[str, list[tuple]]:
    root = parts.xml(part)
    slide = root.find("p:cSld/p:spTree", NS)
    if slide is None:
        raise ValueError("Slide has no shape tree.")
    rels = parts.relationships(part)
    body, title, first_label, pictures = [], "", "", []
    labels = []
    # Absolute positions are unambiguous only for direct children of the slide.
    direct = set(slide)
    picture_boxes = 0
    for shape, hidden_group in _shapes(slide):
        if shape.tag in {P + "sp", P + "cxnSp"}:
            text = _body_text(shape.find("p:txBody", NS))
            ph = shape.find("p:nvSpPr/p:nvPr/p:ph", NS)
            role = ph.get("type", "") if ph is not None else ""
            if role in {"title", "ctrTitle"} and text:
                title = text.splitlines()[0]
            if text:
                if shape in direct and len(labels) < 6 and len(text) <= 85 and (box := _box(shape, size)):
                    props = shape.find("p:nvSpPr/p:cNvPr", NS)
                    if (props is None or props.get("hidden") not in {"true", "1"}) and role not in {"dt", "ftr", "sldNum", "hdr"}:
                        labels.append({"text": text, "box": box})
                body.append(text)
                if not first_label and role not in {"dt", "ftr", "sldNum", "hdr"}:
                    first_label = text.splitlines()[0]
        elif shape.tag == P + "pic":
            picture = _picture(shape, rels, "")
            if hidden_group or _hidden(shape, "p:nvPicPr/p:cNvPr"):
                picture["hidden"] = True
            elif shape in direct and picture_boxes < 24 and (box := _box(shape, size)):
                picture["box"] = box
                picture_boxes += 1
            pictures.append(picture)
        elif shape.tag == P + "graphicFrame":
            frame = shape.find("a:graphic/a:graphicData", NS)
            if frame is None:
                continue
            for row in frame.findall("a:tbl/a:tr", NS):
                body.append(" | ".join(_body_text(cell.find("a:txBody", NS)) for cell in row.findall("a:tc", NS)))
            chart = frame.find("c:chart", NS)
            if chart is not None and (target := _related(rels, chart.get(R + "id"), "chart")):
                body.extend(_chart_lines(parts.xml(target)))
            diagram = frame.find("dgm:relIds", NS)
            if diagram is not None and (target := _related(rels, diagram.get(R + "dm"), "diagramData")):
                for point in parts.xml(target).findall(".//dgm:ptLst/dgm:pt", NS):
                    if point.get("type", "node") in {"node", "asst"}:
                        body.append(_body_text(point.find("dgm:t", NS)))
            preview = frame.find(".//p:oleObj/p:pic", NS)
            if preview is not None:
                props = shape.find("p:nvGraphicFramePr/p:cNvPr", NS)
                picture = _picture(preview, rels, props.get("id", "") if props is not None else "")
                if hidden_group or _hidden(shape, "p:nvGraphicFramePr/p:cNvPr") or _hidden(preview, "p:nvPicPr/p:cNvPr"):
                    picture["hidden"] = True
                pictures.append(picture)
    title = (title or first_label)[:300]
    text = "\n\n".join(filter(None, body)).strip()
    layout = {"slide_labels": labels} if picture_boxes and labels else {}
    sections = [(title or None, "slide_text", text, layout)] if text else []
    slide_images = {}
    for picture in pictures:
        shape_id = picture.pop("shape_id")
        box = picture.pop("box", None)
        hidden = picture.pop("hidden", False)
        record = visuals.picture(**picture, sparse=len(text) < 220)
        # Keep the asset reference next to its own source evidence for retrieval.
        path = record.pop("image_path", None)
        label = picture["title"] or picture["name"] or "Figure"
        content = [f"{prefix}: {record[key]}" for key, prefix in (
            ("description", "Figure description"), ("vector_text", "Embedded vector text"), ("ocr_text", "Image OCR"),
        ) if record.get(key)]
        context = f"{title}\n{label}" if title and title != label else label
        caption = "\n\n".join([context, *content])
        visual = {key: value for key, value in record.items() if key not in {"ocr_text", "vector_text", "description"}}
        visual.update(shape_id=shape_id, has_ocr=bool(record.get("ocr_text")),
                      has_vector_text=bool(record.get("vector_text")), has_description=bool(record.get("description")))
        metadata = {"pictures": [visual]}
        if hidden:
            metadata["hidden_picture"] = True
        if path:
            metadata["image_paths"] = [str(path)]
            if box:
                metadata["picture_box"] = box
            if not hidden:
                slide_images[str(path)] = (bool(content), (record.get("width") or 0) * (record.get("height") or 0))
        sections.append((label[:300], "picture", caption, metadata))

    note_part = next((target for kind, target in rels.values() if kind == "notesSlide"), None)
    if note_part:
        notes = []
        for shape in parts.xml(note_part).findall("./p:cSld/p:spTree/p:sp", NS):
            ph = shape.find("p:nvSpPr/p:nvPr/p:ph", NS)
            if ph is not None and ph.get("type") == "body":
                notes.append(_body_text(shape.find("p:txBody", NS)))
        text = "\n".join(filter(None, notes))
        if text:
            sections.append(("Notes:", "notes", text, {}))
    # Retrieval can rank a slide or its notes above the figure's own OCR passage.
    # Limit siblings to four useful previews; a figure chunk retains its exact asset.
    related_images = sorted(slide_images, key=slide_images.get, reverse=True)[:4]
    if related_images:
        for _, kind, _, metadata in sections:
            if kind != "picture":
                metadata["image_paths"] = related_images
    return title, sections


def _extract_pptx_local(path: Path, options: dict) -> list[dict]:
    from backend.ingestion.pptx_visuals import PptxVisuals
    maximum = max(200, min(20_000, int(options.get("max_chunk_chars", 2000))))
    chunks, total_bytes = [], 0
    with zipfile.ZipFile(path) as archive:
        parts = PresentationParts(archive)
        visuals = PptxVisuals(archive, Path(options["image_dir"]))
        main = next((target for kind, target in parts.relationships("").values() if kind == "officeDocument"), None)
        if not main:
            raise ValueError("PowerPoint presentation part is missing.")
        presentation = parts.xml(main)
        if presentation.tag != P + "presentation":
            raise ValueError("The uploaded file is not a PowerPoint presentation.")
        rels = parts.relationships(main)
        size = _dimensions(presentation.find("p:sldSz", NS), "cx", "cy")
        for number, item in enumerate(presentation.findall("p:sldIdLst/p:sldId", NS), 1):
            target = _related(rels, item.get(R + "id"), "slide")
            if not target:
                raise ValueError("PowerPoint slide relationship is missing.")
            title, sections = _slide(parts, target, visuals, size)
            for heading, kind, text, metadata in sections:
                total_bytes += len(text.encode())
                if total_bytes > MAX_DOCUMENT_TEXT_BYTES:
                    raise ValueError("Converted document text exceeds the processing limit.")
                if kind == "notes" and len(text) > maximum:
                    text = "\n\n".join(text.splitlines())
                for index, piece in enumerate(_split_section({"text": text}, maximum)):
                    if index == 1 and ("slide_labels" in metadata or "picture_box" in metadata):
                        metadata = {k: v for k, v in metadata.items() if k not in {"slide_labels", "picture_box"}}
                    content = piece["text"].strip()
                    if content:
                        chunks.append({"id": f"{path.stem}_chunk_{len(chunks)}", "source_id": path.stem,
                                       "modality": "office", "text": content, "metadata": {
                                           "slide_number": number, "slide_title": title or None,
                                           "section_title": heading, "content_kind": kind, "char_count": len(content),
                                           "original_filename": path.name, **metadata}})
    return chunks


def process_pptx(path: Path, config: dict) -> list[Chunk]:
    maximum = config.get("markdown_processor", {}).get("max_chunk_chars", config.get("pdf_processor", {}).get("max_chunk_chars", 2000))
    destination = processed_data_dir(config).resolve() / "slides" / path.stem
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pptx-", dir=destination) as temp:
        options = {"image_dir": temp, "max_chunk_chars": maximum}
        chunks = [Chunk.model_validate(item) for item in run_parser("pptx", path, options=options)]
        paths = [p for chunk in chunks for p in chunk.metadata.get("image_paths", [])]
        published = publish_parser_assets(paths, Path(temp), destination, max_bytes=MAX_DOCUMENT_ASSET_BYTES)
        for chunk in chunks:
            if "image_paths" in chunk.metadata:
                chunk.metadata["image_paths"] = [published[p] for p in chunk.metadata["image_paths"]]
    return chunks
