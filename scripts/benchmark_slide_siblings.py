"""Test appending complementary native slide sections to unused Fast context.

Run from the repository using the backend environment and pinned local retrieval
models: python -m scripts.benchmark_slide_siblings test_benchmark_lecture/results
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
from statistics import median, mean
from time import perf_counter
import zipfile

import numpy as np

from backend.db.document_store import DocumentStore
from backend.native import top_k_rows
from backend.retrieval.embedder import Embedder
from backend.retrieval.reranker import rerank
from backend.schemas import Chunk, RetrievalResult
from backend.utils.context import prepare_context


def pack(question, ranked):
    return prepare_context(RetrievalResult(chunks=ranked, subgraph=[], routing_mode="dense"), 4000, question=question)


def complete(context, chunks):
    return len(context.chunks) == len(chunks) and all(a.text == b.text for a, b in zip(context.chunks, chunks))


def append_siblings(store, question, ranked, original):
    if not complete(original, ranked):
        return original, ranked
    context, chosen = original, list(ranked)
    seen = set()
    for hit in ranked:
        key = (hit.source_id, hit.metadata["slide_number"])
        if key in seen:
            continue
        seen.add(key)
        target = "slide_text" if hit.metadata["content_kind"] == "notes" else "notes"
        siblings = store.chunks_on_slide(*key, limit=64)
        sibling = next((c for c in siblings if c.metadata["content_kind"] == target), None)
        if sibling and all(c.id != sibling.id for c in chosen):
            trial = [*chosen, sibling]
            packed = pack(question, trial)
            if complete(packed, trial):
                chosen, context = trial, packed
        if len(seen) == 2:
            break
    if not context.text.startswith(original.text):
        raise AssertionError("The supplement changed the original packed context.")
    return context, chosen


def annotated_queries(directory):
    study = directory / "ibm-study"
    prompts = {q["id"]: q["question"] for q in json.loads((study / "fresh-contexts.json").read_text())}
    for item in json.loads((study / "fresh-rubric.json").read_text()):
        if item["evidence_sufficiency"] == "sufficient":
            yield "previous", item["id"], prompts[item["id"]], item["positive_evidence"]
    for item in json.loads((directory / "public-benchmarks/chunking-holdout.json").read_text()):
        yield "holdout", item["id"], item["question"], item["positive_evidence"]


def score(context, refs):
    sources = {c.id: c.text for c in context.chunks}
    matches = [sources.get(r["chunk_id"], "")[r["start"]:r["end"]] == r["text"] for r in refs]
    return {"all_spans": all(matches), "matched_spans": sum(matches), "context_chars": len(context.text)}


def benchmark(directory):
    with zipfile.ZipFile(next(directory.glob("*.lumin"))) as archive:
        by_id = {c.id: c for c in (Chunk.model_validate_json(line) for line in archive.open("chunks.jsonl"))}
        sections = [by_id[k] for k in json.loads(archive.read("embedding_ids.json"))]
        vectors = np.load(BytesIO(archive.read("embeddings.npy")), allow_pickle=False)
        embedder = Embedder(json.loads(archive.read("manifest.json"))["embedding_model"])
    records = []
    with DocumentStore(":memory:") as store:
        store.save_chunks(sections)
        embedder.embed_query("How are the slides organized?")
        rerank("How are the slides organized?", sections[:5], {})
        for cohort, qid, query, refs in annotated_queries(directory):
            start = perf_counter()
            candidates = [sections[i] for i in top_k_rows(vectors @ embedder.embed_query(query), 5)]
            ranked = rerank(query, candidates, {}, max_sources=5)
            if not all("relevancy_score" in c.metadata for c in ranked):
                raise RuntimeError("Local cross-encoder unavailable.")
            original = pack(query, ranked)
            before = perf_counter()
            expanded, extended = append_siblings(store, query, ranked, original)
            end = perf_counter()
            for ref in refs:
                assert by_id[ref["chunk_id"]].text[ref["start"]:ref["end"]] == ref["text"]
            records.append({"cohort": cohort, "id": qid, "gold_spans": len(refs),
                            "original": score(original, refs), "extended": score(expanded, refs),
                            "original_ids": [c.id for c in ranked], "extended_ids": [c.id for c in extended],
                            "retrieval_rerank_pack_ms": round((before-start)*1000, 3),
                            "additional_selection_pack_ms": round((end-before)*1000, 3)})
    summary = {}
    for cohort in ("previous", "holdout"):
        rows = [r for r in records if r["cohort"] == cohort]
        summary[cohort] = {arm: {"all_spans": sum(r[arm]["all_spans"] for r in rows),
                                 "matched_spans": sum(r[arm]["matched_spans"] for r in rows),
                                 "median_chars": median(r[arm]["context_chars"] for r in rows),
                                 "mean_chars": round(mean(r[arm]["context_chars"] for r in rows), 1)}
                           for arm in ("original", "extended")}
        summary[cohort].update(questions=len(rows), gold_spans=sum(r["gold_spans"] for r in rows),
                               changed=sum(r["extended_ids"] != r["original_ids"] for r in rows),
                               median_baseline_ms=median(r["retrieval_rerank_pack_ms"] for r in rows),
                               median_extra_ms=median(r["additional_selection_pack_ms"] for r in rows),
                               mean_extra_ms=mean(r["additional_selection_pack_ms"] for r in rows))
    return {"embedding_model": embedder.model_name, "context_limit_chars": 4000, "summary": summary, "queries": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(benchmark(parser.parse_args().directory), indent=2))
