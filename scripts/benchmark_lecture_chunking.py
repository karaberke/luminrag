"""Compare slide, section and short-note retrieval units on a saved lecture course.

Run with python -m scripts.benchmark_lecture_chunking test_benchmark_lecture/results.
Only questions enter retrieval. Gold spans and page labels score the packed text.
"""

import argparse
import json
import statistics
import unicodedata
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np

from backend.native import top_k_rows
from backend.retrieval.embedder import Embedder
from backend.retrieval.reranker import rerank
from backend.schemas import Chunk, RetrievalResult
from backend.utils.chunking import _split_section
from backend.utils.context import prepare_context


def slide_key(chunk):
    return Path(chunk.metadata["original_filename"]).stem, chunk.metadata["slide_number"]


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("−", "-").split())


def build_views(chunks):
    slides = defaultdict(list)
    children = []
    sections_by_child = []
    for chunk in chunks:
        slides[slide_key(chunk)].append(chunk)
        pieces = [chunk.text]
        if chunk.metadata["content_kind"] == "notes" and len(chunk.text) > 450:
            pieces = [p["text"] for p in _split_section({"text": chunk.text}, 450)]
        for i, piece in enumerate(pieces):
            child = chunk if len(pieces) == 1 else chunk.model_copy(update={"id": f"{chunk.id}/{i}", "text": piece})
            children.append(child)
            sections_by_child.append(chunk)
    parents = {}
    for key, members in slides.items():
        text = "\n\n".join(c.text for c in members)
        parents[key] = members[0].model_copy(update={"id": f"{members[0].id}/slide", "text": text})
    return list(parents.values()), children, sections_by_child, [parents[slide_key(c)] for c in children]


def questions(directory, originals, holdout):
    def load(name):
        return json.loads((directory / name).read_text())
    for row in load("exam-questions-and-rubric.json"):
        pages = {(deck, page) for deck, nums in row["references"].items() for page in nums}
        yield "exam", row["id"], row["question"], pages, []
    for row in load("slide-diagnostic-questions.json"):
        pages = {(row["deck"], page) for page in row["slides"]}
        yield "diagnostics", row["id"], row["question"], pages, [(pages, s) for s in row["evidence_norm_contains"]]
    prompts = {r["id"]: r["question"] for r in load("ibm-study/fresh-contexts.json")}
    annotated = [("anchored", prompts[r["id"]], r) for r in load("ibm-study/fresh-rubric.json")
                 if r["evidence_sufficiency"] == "sufficient"]
    if holdout:
        annotated.extend(("holdout", r["question"], r) for r in json.loads(holdout.read_text()))
    for cohort, question, row in annotated:
        spans = []
        for ref in row["positive_evidence"]:
            source = originals[ref["chunk_id"]]
            if source.text[ref["start"]:ref["end"]] != ref["text"]:
                raise ValueError("The reference span does not match this course snapshot.")
            spans.append(({slide_key(source)}, ref["text"]))
        yield cohort, row["id"], question, set.union(*(pages for pages, _ in spans)), spans


def run(directory, holdout):
    bundle, = directory.glob("*.lumin")
    with zipfile.ZipFile(bundle) as z:
        originals = {c.id: c for c in (Chunk.model_validate_json(line) for line in z.open("chunks.jsonl"))}
        sections = [originals[k] for k in json.loads(z.read("embedding_ids.json"))]
        matrix = np.load(BytesIO(z.read("embeddings.npy")), allow_pickle=False)
        embedder = Embedder(json.loads(z.read("manifest.json"))["embedding_model"])
    parents, children, parent_sections, parent_slides = build_views(sections)
    slide_lookup = {slide_key(c): c for c in parents}
    indexes = {"section": sections, "slide": parents, "short_note": children}
    vectors = {"section": matrix}
    cache = {c.text: v for c, v in zip(sections, matrix, strict=True)}
    for name in ("slide", "short_note"):
        rows = indexes[name]
        missing = list(dict.fromkeys(c.text for c in rows if c.text not in cache))
        cache.update(zip(missing, embedder.embed(missing), strict=True))
        vectors[name] = np.stack([cache[c.text] for c in rows])
    records = []
    for cohort, qid, query, gold_pages, spans in questions(directory, originals, holdout):
        query_vector = embedder.embed_query(query)
        rankings = {name: top_k_rows(m @ query_vector, min(len(m), 5)) for name, m in vectors.items()}
        candidates = {name: [indexes[name][i] for i in ranks] for name, ranks in rankings.items()}
        matched_slides = dict.fromkeys(slide_key(c) for c in candidates["section"])
        candidates["section_to_slide"] = [slide_lookup[key] for key in matched_slides]
        # Preserve the five-child shortlist, even when children address the same parent.
        for name, parent_for_row in (("short_to_section", parent_sections), ("short_to_slide", parent_slides)):
            parents_by_id = {}
            for i in rankings["short_note"]:
                parent = parent_for_row[i]
                parents_by_id[parent.id] = parent
            candidates[name] = list(parents_by_id.values())
        for arm, rows in candidates.items():
            ranked = rerank(query, rows, {})
            if any("relevancy_score" not in c.metadata for c in ranked):
                raise RuntimeError("Expected the local cross-encoder.")
            context = prepare_context(RetrievalResult(chunks=ranked, subgraph=[], routing_mode="dense"), 4000,
                                      question=query)
            visible = [(slide_key(c), normalize(c.text)) for c in context.chunks]
            covered = [any(page in allowed and normalize(span) in text for page, text in visible)
                       for allowed, span in spans]
            records.append({"cohort": cohort, "id": qid, "arm": arm, "context_chars": len(context.text),
                            "page_hit": any(page in gold_pages for page, _ in visible),
                            "all_text": all(covered) if covered else None})
    summary = {}
    for arm in candidates:
        metrics = {}
        for cohort in dict.fromkeys(r["cohort"] for r in records):
            subset = [r for r in records if r["cohort"] == cohort and r["arm"] == arm]
            scores = [r["all_text"] for r in subset if r["all_text"] is not None]
            metrics[cohort] = {"questions": len(subset), "page_hit": sum(r["page_hit"] for r in subset),
                               "text_scored": len(scores), "all_text": sum(scores),
                               "median_context_chars": statistics.median(r["context_chars"] for r in subset)}
        summary[arm] = metrics
    return {"model": embedder.model_name, "vector_rows": {k: len(v) for k, v in vectors.items()},
            "summary": summary, "queries": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--holdout", type=Path, help="Additional frozen source-annotated questions")
    args = parser.parse_args()
    print(json.dumps(run(args.directory, args.holdout), indent=2))
