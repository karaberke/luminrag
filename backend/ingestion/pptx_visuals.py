"""Bounded, offline picture extraction in the PowerPoint parser worker."""
from __future__ import annotations

import hashlib
import io
import math
import os
from pathlib import Path, PurePosixPath
import re
import select
import shutil
import struct
import subprocess
import tempfile
import time
from xml.etree import ElementTree as ET
import zipfile

from defusedxml.ElementTree import DefusedXMLParser
from defusedxml.common import DefusedXmlException
from PIL import Image, UnidentifiedImageError

from backend.utils.ingestion_limits import MAX_IMAGE_PIXELS

MIB = 1024 * 1024
_MAX_MEMBER = 16 * MIB
_MAX_INPUT = 100 * MIB
_MAX_OUTPUT = 32 * MIB
_MAX_ASSETS = 300
_MAX_SIDE = 1440
_MAX_OCR_SECONDS = 24
_MAX_DENSE_OCR_SECONDS = 5
_MAX_WMF_SECONDS = 4
_MAX_TEXT = 4096
_RASTER = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".gif": "GIF",
           ".webp": "WEBP", ".bmp": "BMP", ".tif": "TIFF", ".tiff": "TIFF"}
_SVG = "{http://www.w3.org/2000/svg}"
_XLINK = "{http://www.w3.org/1999/xlink}href"
_GENERIC = re.compile(r"(?:picture|image|graphic|object|slide|rectangle|drawing|group|online media|content placeholder)\s*\d*|"
                      r"[^\s]+\.(?:png|gif|bmp|jpe?g|tiff?|svg|emf|wmf)|edittex|txp_fig", re.I)


def _description(*values: str) -> str:
    parts = []
    for value in values:
        value = " ".join(value.split())[:1024]
        if value and not _GENERIC.fullmatch(value) and value not in parts:
            parts.append(value)
    return " ".join(parts)[:1024]


def _svg_contents(data: bytes) -> tuple[str, Image.Image | None]:
    """Read vector text and Matplotlib glyph comments. Render only inert path geometry."""
    if len(data) > MIB:
        return "", None
    root = ET.fromstring(data, parser=DefusedXMLParser(target=ET.TreeBuilder(insert_comments=True)))
    if root.tag != _SVG + "svg":
        return "", None
    text = []
    pending = [root]
    while pending:
        el = pending.pop()
        if el.tag in {_SVG + "metadata", _SVG + "defs", _SVG + "style", _SVG + "script"}:
            continue
        if el.tag in {_SVG + "text", _SVG + "title", _SVG + "desc"}:
            value = " ".join("".join(el.itertext()).split())
            if value:
                text.append(value)
        else:
            if el.tag == _SVG + "g" and re.fullmatch(r"text_\d+", el.get("id", "")):
                text.extend(c.text.strip() for c in el if c.tag is ET.Comment and c.text and c.text.strip())
            pending.extend(reversed(el))
    label = "\n".join(dict.fromkeys(text))[:_MAX_TEXT]
    try:
        left, top, width, height = (float(n) for n in root.get("viewBox", "").replace(",", " ").split())
        if not all(math.isfinite(n) for n in (left, top, width, height)) or not 0 < min(width, height) <= max(width, height) <= 10000:
            return label, None
    except ValueError:
        return label, None

    # The renderer receives newly constructed geometry. Only local references
    # to a single path can be retained, excluding images, CSS, nested use and URLs.
    supported = {"svg", "g", "defs", "path", "use", "style", "metadata", "title", "desc"}
    if any(isinstance(el.tag, str) and el.tag.startswith(_SVG) and el.tag[len(_SVG):] not in supported
           for el in root.iter()):
        return label, None
    paths = {el.get("id"): el for el in root.iter(_SVG + "path") if el.get("id")}
    geometry_size = 0
    def geometry(el, depth):
        nonlocal geometry_size
        if depth > 32 or el.tag not in {_SVG + "g", _SVG + "path", _SVG + "use"}:
            return None
        group = ET.Element("g")
        transform = el.get("transform", "")
        if transform:
            if len(transform) > 256 or not re.fullmatch(r"[A-Za-z0-9,().+\s-]+", transform):
                return None
            group.set("transform", transform)
        style = dict(s.split(":", 1) for s in el.get("style", "").replace(" ", "").split(";") if ":" in s)
        for prop in ("fill", "stroke", "stroke-width"):
            value = el.get(prop, style.get(prop, ""))
            if re.fullmatch(r"#[a-fA-F0-9]{3,8}|none|black|white|\d+(?:\.\d+)?", value):
                group.set(prop, value)
        if el.tag == _SVG + "path":
            d = el.get("d", "")
            geometry_size += len(d)
            if geometry_size > 2 * MIB:
                raise ValueError("SVG geometry limit")
            if d and re.fullmatch(r"[MmZzLlHhVvCcSsQqTtAaEe\d.,+\s-]+", d):
                ET.SubElement(group, "path", {"d": d})
        elif el.tag == _SVG + "use":
            target = el.get(_XLINK, el.get("href", ""))
            if target.startswith("#") and target[1:] in paths:
                x, y = el.get("x", "0"), el.get("y", "0")
                if re.fullmatch(r"[-+.\deE]+", x) and re.fullmatch(r"[-+.\deE]+", y):
                    translated = ET.SubElement(group, "g", {"transform": f"translate({x} {y})"})
                    glyph = geometry(paths[target[1:]], depth + 1)
                    if glyph is not None:
                        translated.append(glyph)
        else:
            for child in el:
                part = geometry(child, depth + 1)
                if part is not None:
                    group.append(part)
        return group

    safe = ET.Element("svg", {"xmlns": _SVG[1:-1], "viewBox": f"{left} {top} {width} {height}",
                              "width": str(width), "height": str(height)})
    try:
        for child in root:
            part = geometry(child, 0)
            if part is not None:
                safe.append(part)
        if not safe.findall(".//path"):
            return label, None
        import pymupdf
        with pymupdf.open(stream=ET.tostring(safe), filetype="svg") as document:
            scale = min(4., _MAX_SIDE / max(width, height))
            pixmap = document[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            return label, Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    except (ValueError, RuntimeError, OverflowError):
        return label, None


_IDENTITY = ((0, 0, 0, 0), 0, False, False)


def _placement(image: Image.Image, transform: tuple) -> Image.Image:
    crop, rotation, flip_h, flip_v = transform
    if any(crop):
        l, t, r, b = crop
        w, h = image.size
        box = (w * l / 100000, h * t / 100000, w * (1 - r / 100000), h * (1 - b / 100000))
        width, height = box[2] - box[0], box[3] - box[1]
        if not all(math.isfinite(n) for n in box) or width <= 0 or height <= 0:
            raise ValueError("Invalid picture crop")
        scale = min(1., _MAX_SIDE / max(width, height))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = image.transform(size, Image.Transform.EXTENT, box, resample=Image.Resampling.BICUBIC, fillcolor="white")
    if flip_h:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if flip_v:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if rotation:
        image.thumbnail((_MAX_SIDE, _MAX_SIDE))
        image = image.rotate(-rotation / 60000, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="white")
    image.thumbnail((_MAX_SIDE, _MAX_SIDE), Image.Resampling.LANCZOS)
    return image


def _png_pixels(data: bytes) -> bytes:
    # Old Office exporters can write invalid compressed textual metadata.
    # Retain the original pixel/palette/transparency chunks for strict Pillow decoding.
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return data
    parts = [data[:8]]
    pos = 8
    while pos + 12 <= len(data):
        end = pos + 12 + int.from_bytes(data[pos:pos + 4], "big")
        if end > len(data):
            return data
        kind = data[pos + 4:pos + 8]
        if kind not in {b"iTXt", b"tEXt", b"zTXt"}:
            parts.append(data[pos:end])
        pos = end
        if kind == b"IEND":
            break
    return b"".join(parts)


def _raster(data: bytes, fmt: str, transform: tuple = _IDENTITY) -> Image.Image | None:
    # Reject implausible dimensions before a decoder allocates the pixel buffer.
    if fmt == "PNG":
        data = _png_pixels(data)
    with Image.open(io.BytesIO(data), formats=[fmt]) as im:
        if min(im.size) <= 1 or im.width * im.height > MAX_IMAGE_PIXELS:
            return None
        if not any(transform[0]):
            im.thumbnail((_MAX_SIDE, _MAX_SIDE), Image.Resampling.LANCZOS)
        if im.has_transparency_data:
            rgba = im.convert("RGBA")
            image = Image.new("RGB", im.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            image = im.convert("RGB")
        return _placement(image, transform)


def _emf_bitmap(data: bytes) -> Image.Image | None:
    """Handle a complete untransformed bitmap in an EMF (single SRCCOPY record)."""
    if len(data) < 108 or struct.unpack_from("<I", data)[0] != 1:
        return None
    start = struct.unpack_from("<I", data, 4)[0]
    if start < 88 or start + 80 > len(data):
        return None
    kind, size = struct.unpack_from("<II", data, start)
    if kind != 81 or size < 80 or start + size + 20 != len(data):
        return None
    if struct.unpack_from("<II", data, start + size) != (14, 20):
        return None
    x, y, sx, sy, w, h, bmi, bmi_size, bits, bits_size, usage, rop, dw, dh = struct.unpack_from("<6i6I2i", data, start + 24)
    if (x, y, sx, sy, usage, rop, dw, dh) != (0, 0, 0, 0, 0, 0x00CC0020, w, h):
        return None
    if bmi < 80 or bmi_size < 40 or bits != bmi + bmi_size or bits + bits_size > size:
        return None
    if struct.unpack_from("<ii", data, start + bmi + 4) != (w, h):
        return None
    return _raster(data[start + bmi:start + bits + bits_size], "DIB")


def _ocr_lines(output: bytes) -> str:
    groups: dict[tuple[bytes, ...], list[str]] = {}
    for row in output.splitlines():
        fields = row.split(b"\t", 11)
        if len(fields) != 12 or fields[0] != b"5":
            continue
        try:
            confident = float(fields[10]) >= 60
        except ValueError:
            continue
        word = fields[11].decode("utf-8", "replace").strip()
        if confident and word:
            groups.setdefault(tuple(fields[1:5]), []).append(word)
    lines = [" ".join(words) for words in groups.values()]
    return "\n".join(line for line in lines if any(c.isalnum() for c in line))[:_MAX_TEXT]


def _run_ocr(command, output, timeout: float) -> int:
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.DEVNULL,
                          env={**os.environ, "OMP_THREAD_LIMIT": "1"}) as process:
        try:
            if hasattr(os, "pidfd_open"):
                try:
                    pidfd = os.pidfd_open(process.pid)
                except OSError:
                    pass  # Older kernels and restricted containers can still wait normally.
                else:
                    try:
                        # Python 3.11's timed wait can sleep for 50 ms after each image finishes.
                        waiter = select.poll()
                        waiter.register(pidfd, select.POLLIN)
                        if not waiter.poll(math.ceil(timeout * 1000)) and process.poll() is None:
                            raise subprocess.TimeoutExpired(command, timeout)
                        return process.wait()
                    finally:
                        os.close(pidfd)
            return process.wait(timeout=timeout)
        except BaseException:
            process.kill()
            raise


class PptxVisuals:
    """One deck's previews and OCR cache. Archive pathnames never become filesystem paths."""

    def __init__(self, archive: zipfile.ZipFile, image_dir: Path | None):
        self.archive = archive
        self.image_dir = Path(image_dir) if image_dir is not None else None
        self.by_member: dict[tuple, dict] = {}
        self.by_hash: dict[str, dict] = {}
        self.input_bytes = self.output_bytes = self.preview_count = 0
        self.ocr_seconds = self.dense_ocr_seconds = self.wmf_seconds = 0.
        self.tesseract = shutil.which("tesseract")
        self.wmf_converter = shutil.which("wmf2gd")

    def _wmf(self, data: bytes) -> Image.Image | None:
        if not self.wmf_converter or self.image_dir is None or self.wmf_seconds >= _MAX_WMF_SECONDS:
            return None
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(dir=self.image_dir) as directory:
                source = Path(directory) / "source.wmf"
                output = Path(directory) / "preview.png"
                source.write_bytes(data)
                command = [self.wmf_converter, f"--maxwidth={_MAX_SIDE}", f"--maxheight={_MAX_SIDE}", "--maxpect",
                           "-o", str(output), str(source)]
                p = subprocess.run(command, cwd=directory, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=1, check=False)
                if p.returncode == 0 and output.is_file() and 0 < output.stat().st_size <= 8 * MIB:
                    return _raster(output.read_bytes(), "PNG")
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            self.wmf_seconds += time.monotonic() - started
        return None

    def _recognize(self, path: Path, sparse: bool) -> tuple[str, str]:
        if not self.tesseract:
            return "", "ocr_unavailable"
        remaining = _MAX_OCR_SECONDS - self.ocr_seconds
        if not sparse:
            remaining = min(remaining, _MAX_DENSE_OCR_SECONDS - self.dense_ocr_seconds)
        if remaining < 0.15:
            return "", "ocr_budget"
        started = time.monotonic()
        try:
            # Fixed argv, trusted re-encoded JPEG, one CPU thread. Spool stdout so
            # a pathological page cannot allocate an unbounded response in Python.
            with tempfile.TemporaryFile() as out:
                command = [self.tesseract, str(path), "stdout", "-l", "eng", "-c", "tessedit_create_tsv=1"]
                if _run_ocr(command, out, min(3., remaining)):
                    return "", "ocr_failed"
                out.seek(0)
                text = _ocr_lines(out.read(512 * 1024))
                return text, "ocr_text" if text else "no_usable_ocr"
        except (OSError, subprocess.TimeoutExpired):
            return "", "ocr_failed"
        finally:
            seconds = time.monotonic() - started
            self.ocr_seconds += seconds
            if not sparse:
                self.dense_ocr_seconds += seconds

    def _extract(self, target: str, sparse: bool, transform: tuple) -> dict:
        result = dict(asset_id=None, image_path=None, ocr_text="", vector_text="", status="unsupported")
        fmt = PurePosixPath(target).suffix.lower()
        if fmt not in {*_RASTER, ".wmf", ".emf", ".svg"}:
            return result
        try:
            info = self.archive.getinfo(target)
        except KeyError:
            return result
        if (info.file_size > _MAX_MEMBER or self.input_bytes + info.file_size > _MAX_INPUT
                or self.preview_count >= _MAX_ASSETS):
            return {**result, "status": "asset_budget"}
        self.input_bytes += info.file_size
        data = self.archive.read(info)
        digest = hashlib.sha256(data).hexdigest()
        if transform != _IDENTITY:
            digest = hashlib.sha256((digest + repr(transform)).encode("ascii")).hexdigest()
        if digest in self.by_hash:
            return self.by_hash[digest]
        result["asset_id"] = digest
        try:
            if fmt == ".svg":
                result["vector_text"], image = _svg_contents(data)
            elif fmt == ".wmf":
                image = self._wmf(data)
            elif fmt == ".emf":
                image = _emf_bitmap(data)
            else:
                image = _raster(data, _RASTER[fmt], transform)
            if fmt not in _RASTER and transform != _IDENTITY:
                if image is not None:
                    image = _placement(image, transform)
                if any(transform[0]):
                    # Text may refer to an invisible portion of the vector drawing.
                    result["vector_text"] = ""
            if image is not None and self.image_dir is not None:
                with image:
                    out = io.BytesIO()
                    image.save(out, "JPEG", quality=88)
                    data_length = out.tell()
                    if self.output_bytes + data_length > _MAX_OUTPUT:
                        result["status"] = "asset_budget"
                    else:
                        path = self.image_dir / f"slide_{self.preview_count + 1:04}.jpg"
                        path.write_bytes(out.getvalue())
                        self.preview_count += 1
                        self.output_bytes += data_length
                        result.update(image_path=str(path), width=image.width, height=image.height, status="preview")
                        if not result["vector_text"] and min(image.size) >= 14 and image.width * image.height >= 3000:
                            result["ocr_text"], result["status"] = self._recognize(path, sparse)
            if result["vector_text"]:
                result["status"] = "vector_text"
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ET.ParseError,
                DefusedXmlException, ValueError, RuntimeError, OverflowError, struct.error):
            result["status"] = "invalid_image"
        self.by_hash[digest] = result
        return result

    def _member(self, target: str | None, sparse: bool, transform: tuple) -> dict:
        key = (target, transform)
        if key not in self.by_member:
            self.by_member[key] = self._extract(target or "", sparse, transform)
        result = self.by_member[key]
        # A first placement on a text-heavy slide may have exhausted its smaller
        # OCR allowance. An image-only reuse can still use the remaining budget.
        if sparse and result["status"] == "ocr_budget" and self.ocr_seconds < _MAX_OCR_SECONDS - 0.15:
            result["ocr_text"], result["status"] = self._recognize(Path(result["image_path"]), sparse)
        return result

    def picture(self, target: str | None, *, description: str = "", title: str = "", name: str = "",
                svg_target: str | None = None, sparse: bool = True, crop: tuple = (0, 0, 0, 0),
                rotation: int = 0, flip_h: bool = False, flip_v: bool = False) -> dict:
        """Return placement metadata. Repeated bytes share OCR and a single preview."""
        transform = (tuple(crop), rotation % (360 * 60000), bool(flip_h), bool(flip_v))
        result = self._member(svg_target or target, sparse, transform)
        if svg_target and target and not result["image_path"]:
            fallback = self._member(target, sparse, transform)
            if fallback["image_path"]:
                result = {**fallback, "vector_text": result["vector_text"]}
                if result["vector_text"]:
                    result["status"] = "vector_text"
        return {**result, "description": _description(description, title) or _description(name)}
