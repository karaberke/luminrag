"""Compare dense retrieval with two local CPU embedding models at a fixed top five.

Run with python -m scripts.benchmark_embeddings techslides DATASET_DIR or
python -m scripts.benchmark_embeddings course EXPORTED_BUNDLE STUDY_DIR.
The TechSlides input and optional pyarrow dependency match benchmark_techslides.
The course study has fresh-contexts.json and fresh-rubric.json. A first run
downloads the original author's quantized AVX-512 VNNI ONNX export of E5.
Timings cover that CPU-specific runtime. No question or passage leaves the machine.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time
import zipfile

import numpy as np

from backend.native import top_k_rows
from backend.retrieval.e5 import MODEL_NAME as E5
from backend.retrieval.embedder import EMBEDDING_BATCH_SIZE, Embedder
from backend.retrieval.vector_retriever import _KEYWORD_CANDIDATES, _fuse_rankings, _presentation_terms
from backend.utils.models import MODEL_MANIFEST


BGE = "BAAI/bge-small-en-v1.5"
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def techslides(args):
    import pyarrow.parquet as pq
    from scripts.benchmark_techslides import REVISION as DATASET_REVISION, load_slides

    selection = {"dataset_revision": DATASET_REVISION, "decks": args.decks,
                 "tesseract": subprocess.check_output([args.tesseract, "--version"], text=True).splitlines()[0]}
    if args.ocr_cache and args.ocr_cache.is_file():
        cached = json.loads(args.ocr_cache.read_text())
        if cached.get("selection") != selection:
            raise ValueError("The OCR cache was created for a different dataset, deck count or OCR version.")
        passages = cached["passages"]
    else:
        chunks, _ = load_slides(args.dataset, args.decks, args.tesseract, args.ocr_workers)
        passages = {c.id: c.text for c in chunks}
        if args.ocr_cache:
            args.ocr_cache.write_text(json.dumps({"selection": selection, "passages": passages}))
    positive = [r for r in pq.read_table(args.dataset / "qrels").to_pylist() if r["score"] > 0]
    gold = {r["query-id"]: str(r["corpus-id"]) for r in positive}
    if len(gold) != len(positive):
        raise ValueError("Expected one labeled page per question for this TechSlides revision.")
    queries = [(str(r["query-id"]), form, r[form], {gold[r["query-id"]]})
               for r in pq.read_table(args.dataset / "queries").to_pylist() if gold[r["query-id"]] in passages
               for form in ("query", "rephrase_level_3")]
    return passages, queries


def course(args):
    with zipfile.ZipFile(args.bundle) as bundle:
        chunk_text = {r["id"]: r["text"] for r in map(json.loads, bundle.open("chunks.jsonl"))}
        passages = {cid: chunk_text[cid] for cid in json.loads(bundle.read("embedding_ids.json"))}
    rubric = json.loads((args.study / "fresh-rubric.json").read_text())
    gold = {r["id"]: {e["chunk_id"] for e in r["positive_evidence"]}
            for r in rubric if r["evidence_sufficiency"] == "sufficient"}
    cases = json.loads((args.study / "fresh-contexts.json").read_text())
    questions = [(r["id"], "answerable", r["question"], gold[r["id"]]) for r in cases if r["id"] in gold]
    if args.holdout:
        for r in json.loads(args.holdout.read_text()):
            questions.append((r["id"], "holdout", r["question"], {e["chunk_id"] for e in r["positive_evidence"]}))
    return passages, questions


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    return {group: {"questions": len(cases),
                    "all_gold_at_5": sum(len(r["gold_ranks_at_5"]) == r["gold_count"] for r in cases),
                    "hit_at_1": sum(1 in r["gold_ranks_at_5"] for r in cases),
                    "mrr_at_5": np.mean([1 / r["gold_ranks_at_5"][0] if r["gold_ranks_at_5"] else 0 for r in cases]),
                    "encode_p50_ms": np.median([r["encode_ms"] for r in cases]),
                    "process_cpu_p50_ms": np.median([r["cpu_ms"] for r in cases]),
                    "p50_ms": np.median([r["query_ms"] for r in cases]),
                    "p95_ms": np.percentile([r["query_ms"] for r in cases], 95)}
            for group, cases in groups.items()}


def search_keywords(db, ids, question):
    terms = _presentation_terms(question)
    if not terms:
        return []
    hits = db.execute("SELECT rowid FROM passages WHERE passages MATCH ? ORDER BY rank, rowid LIMIT ?",
                      (terms, _KEYWORD_CANDIDATES))
    return [ids[i] for (i,) in hits]


def evaluate(passages, questions, args):
    ids = list(passages)
    if not questions or any(not gold or not gold.issubset(passages) for _, _, _, gold in questions):
        raise ValueError("Every scored question requires labeled evidence in the candidate pool.")
    unique = list(dict.fromkeys(passages.values()))
    positions = {text: i for i, text in enumerate(unique)}
    offsets = [positions[text] for text in passages.values()]
    data = {"candidate_sha256": hashlib.sha256(json.dumps(passages).encode()).hexdigest(),
            "candidates": len(ids), "unique_texts": len(unique), "queries": len(questions),
            "threads": os.getenv("LUMIN_MODEL_THREADS", "2"), "batch_size": EMBEDDING_BATCH_SIZE, "models": {}}
    models = {"bge": (BGE,), "e5": (E5,), "both": (BGE, E5)}
    if args.hybrid:
        db = sqlite3.connect(":memory:")
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(text, content='', tokenize='porter unicode61')")
        db.executemany("INSERT INTO passages(rowid,text) VALUES (?,?)", enumerate(passages.values()))
    for name in models[args.model]:
        model = Embedder(name)
        model.embed_query("warmup")
        revision = MODEL_MANIFEST[name]["revision"]
        index_file = None
        if args.vector_cache:
            args.vector_cache.mkdir(parents=True, exist_ok=True)
            index_file = args.vector_cache / f"{data['candidate_sha256']}-{revision}.npy"
        index_seconds = None
        if index_file and index_file.exists():
            vectors = np.load(index_file, allow_pickle=False)
        else:
            start = perf_counter()
            vectors = model.embed(unique)[offsets]
            index_seconds = perf_counter() - start
            if index_file:
                with NamedTemporaryFile(dir=index_file.parent, delete=False) as output:
                    pending = Path(output.name)
                    try:
                        np.save(output, vectors, allow_pickle=False)
                        output.close()
                        pending.replace(index_file)
                    finally:
                        pending.unlink(missing_ok=True)
        if (vectors.shape != (len(ids), 384) or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)):
            raise ValueError("Expected finite, normalized passage vectors.")
        for instruction in (["", BGE_INSTRUCTION] if name == BGE else [""]):
            by_method = defaultdict(list)
            for qid, group, question, gold in questions:
                start = perf_counter()
                start_cpu = process_time()
                vector = model.embed_query(instruction + question)
                encode_ms = (perf_counter() - start) * 1000
                scores = vectors @ vector
                dense = [ids[i] for i in top_k_rows(scores, 5)]
                arms = [("", dense, perf_counter(), process_time())]
                if args.hybrid:
                    keywords = search_keywords(db, ids, question)
                    if keywords:
                        candidates = [ids[i] for i in top_k_rows(scores, min(_KEYWORD_CANDIDATES, len(scores)))]
                        hybrid = _fuse_rankings(candidates, keywords, 5)
                    else:
                        hybrid = dense
                    arms.append((" (conditional hybrid)", hybrid, perf_counter(), process_time()))
                for method, top, end, cpu_end in arms:
                    ranks = [i for i, cid in enumerate(top, 1) if cid in gold]
                    by_method[method].append({"id": qid, "group": group, "gold_count": len(gold),
                                              "gold_ranks_at_5": ranks, "query_ms": round(1000 * (end - start), 3),
                                              "encode_ms": round(encode_ms, 3), "cpu_ms": round(1000 * (cpu_end - start_cpu), 3)})
            for method, rows in by_method.items():
                data["models"][name + (" (query instruction)" if instruction else "") + method] = {
                    "revision": revision, "index_seconds": index_seconds, "summary": summarize(rows), "rows": rows}
    if args.hybrid:
        db.close()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("both", "bge", "e5"), default="both")
    parser.add_argument("--vector-cache", type=Path, help="Reuse embeddings keyed by the corpus and model revision.")
    parser.add_argument("--hybrid", action="store_true", help="Also score conditional BM25 rank fusion.")
    commands = parser.add_subparsers(dest="corpus", required=True)
    slides = commands.add_parser("techslides")
    slides.add_argument("dataset", type=Path)
    slides.add_argument("--decks", type=int, default=4)
    slides.add_argument("--ocr-cache", type=Path, help="Reuse the OCR for exactly this selection of decks.")
    slides.add_argument("--tesseract", default="tesseract")
    slides.add_argument("--ocr-workers", type=int, choices=range(1, 5), default=1)
    lectures = commands.add_parser("course")
    lectures.add_argument("bundle", type=Path)
    lectures.add_argument("study", type=Path)
    lectures.add_argument("--holdout", type=Path)
    args = parser.parse_args()
    passages, questions = (techslides if args.corpus == "techslides" else course)(args)
    print(json.dumps(evaluate(passages, questions, args), indent=2))


if __name__ == "__main__":
    main()
