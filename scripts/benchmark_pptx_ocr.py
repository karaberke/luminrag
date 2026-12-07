"""Measure isolated PPTX extraction with the previous and current OCR subprocess waits.

Run with python -m scripts.benchmark_pptx_ocr test_benchmark_lecture --workers 2.
Both arms use the same Tesseract executable, language, JPEG previews and OCR budgets.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
from unittest.mock import patch

from backend.ingestion import pptx_visuals
from backend.ingestion.pptx_processor import _extract_pptx_local


def previous_wait(command, output, timeout):
    return subprocess.run(command, stdout=output, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                          env={**os.environ, "OMP_THREAD_LIMIT": "1"}, timeout=timeout).returncode


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def extract(deck, wait):
    with tempfile.TemporaryDirectory() as directory, patch.object(pptx_visuals, "_run_ocr", wait):
        cpu = os.times()
        start = time.perf_counter()
        chunks = _extract_pptx_local(deck, {"image_dir": directory})
        wall = time.perf_counter() - start
        seconds = sum(os.times()[:4]) - sum(cpu[:4])
        files = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(directory).glob("*.jpg")}
        counts = Counter()
        slides, content, pictures, ocr = set(), [], [], {}
        companion_images = []
        for c in chunks:
            meta = c["metadata"]
            kind = meta["content_kind"]
            counts[kind] += 1
            slides.add(meta["slide_number"])
            sources = [files[p] for p in meta.get("image_paths", [])]
            context = (c["id"], meta["slide_number"], meta["slide_title"], meta["section_title"])
            if kind == "picture":
                visual = meta["pictures"][0]
                caption, _, text = c["text"].partition("\n\nImage OCR: ")
                pictures.append((context, visual["shape_id"], visual["asset_id"], caption, sources))
                if text:
                    ocr[c["id"]] = fingerprint(text)
            else:
                content.append((context, kind, c["text"], sources))
                companion_images.append((context, sources))
    return {
        "wall_s": round(wall, 3), "process_and_child_cpu_s": round(seconds, 3), "slides": len(slides),
        "chunk_counts": dict(counts), "native_evidence_sha256": fingerprint(content),
        "native_content_sha256": fingerprint([row[:3] for row in content]),
        "companion_images_sha256": fingerprint(companion_images),
        "picture_evidence_sha256": fingerprint(pictures), "ocr_placements": len(ocr),
    }, ocr


def compare(task):
    order, path = task
    waits = [("previous", previous_wait), ("current", pptx_visuals._run_ocr)]
    results, ocr = {}, {}
    for name, wait in (reversed(waits) if order % 2 else waits):
        results[name], ocr[name] = extract(path, wait)
    previous, current = ocr["previous"], ocr["current"]
    results["ocr_added"] = len(current.keys() - previous.keys())
    results["ocr_lost"] = len(previous.keys() - current.keys())
    results["ocr_changed"] = sum(previous[key] != current[key] for key in previous.keys() & current.keys())
    return path.name, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="independent deck pairs to run in parallel")
    args = parser.parse_args()
    decks = sorted(args.corpus.glob("*.pptx"))
    tesseract = shutil.which("tesseract")
    if not decks or args.workers < 1 or not tesseract:
        parser.error("Supply a directory of PPTX files, positive worker count, and a local Tesseract installation")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = dict(pool.map(compare, enumerate(decks)))
    output = {"python": platform.python_version(), "platform": platform.system(), "workers": args.workers,
              "tesseract": subprocess.check_output([tesseract, "--version"], text=True).splitlines()[0],
              "decks": rows}
    print(json.dumps(output, indent=2))
