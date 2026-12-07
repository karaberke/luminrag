r"""Compare LuminRAG's first-stage page retrieval on IBM REAL-MM-RAG TechSlides.

Use the repository backend environment with pyarrow and English Tesseract. Fetch only
corpus/, queries/ and qrels/ from ibm-research/REAL-MM-RAG_TechSlides_BEIR at
614ad5cac2edd86756045f04075d335a3825a692 into a local directory. For example:

    hf download ibm-research/REAL-MM-RAG_TechSlides_BEIR --repo-type dataset \
      --revision 614ad5cac2edd86756045f04075d335a3825a692 --local-dir /path/to/dataset \
      --include 'corpus/*' 'queries/*' 'qrels/*'
    python -m scripts.benchmark_techslides /path/to/dataset > techslides.json

The same four complete decks serve as the candidate pool for both query forms.
Pass --decks 61 for the whole corpus. No reader or external model API is used.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import pyarrow.parquet as pq

from backend.db.document_store import DocumentStore
from backend.ingestion.pptx_visuals import _ocr_lines
from backend.retrieval.embedder import Embedder
from backend.retrieval.vector_retriever import VectorIndex, _STOP_WORDS, retrieve_dense
from backend.schemas import Chunk


REVISION = "614ad5cac2edd86756045f04075d335a3825a692"
MODEL = "BAAI/bge-small-en-v1.5"


def labeled_rank(hits, page):
    return next((rank for rank, candidate in enumerate(hits[:5], 1) if candidate == page), None)


def read_slide(row, tesseract):
    result = subprocess.run(
        [tesseract, "stdin", "stdout", "-l", "eng", "-c", "tessedit_create_tsv=1"],
        input=row["image"]["bytes"], capture_output=True, check=True, timeout=45,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    # The adapter marks rendered slides as office passages to exercise the PPTX-only path.
    # Only OCR enters the text index. Empty pages are kept among the distractors.
    deck = row["doc-id"]
    return Chunk(id=str(row["corpus-id"]), source_id=deck, modality="office",
                 text=_ocr_lines(result.stdout), metadata={"original_filename": f"{deck}.pptx"})


def load_slides(directory, deck_count, tesseract, workers):
    shards = sorted((directory / "corpus").glob("*.parquet"))
    if sum(pq.read_metadata(shard).num_rows for shard in shards) != 1963:
        raise ValueError(f"Expected the complete 1,963-page TechSlides corpus at {REVISION}.")
    deck_names = {name for shard in shards
                  for name in pq.read_table(shard, columns=["doc-id"]).column(0).to_pylist()}
    if not 1 <= deck_count <= len(deck_names):
        raise ValueError(f"Expected between 1 and {len(deck_names)} decks")
    decks = sorted(deck_names, key=lambda name: hashlib.sha256(name.encode()).digest())[:deck_count]
    chunks = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(
                    batch_size=16, columns=["doc-id", "corpus-id", "image"], use_threads=False):
                selected = (row for row in batch.to_pylist() if row["doc-id"] in decks)
                chunks.extend(pool.map(partial(read_slide, tesseract=tesseract), selected))
    return chunks, decks


def evaluate(directory, chunks):
    index = VectorIndex(Embedder(MODEL))
    index.build(chunks)
    store = DocumentStore(":memory:")
    try:
        store.save_chunks(chunks)
        page_ids = set(index.chunk_ids)
        qrels = pq.read_table(directory / "qrels", columns=["query-id", "corpus-id", "score"]).to_pylist()
        gold = {r["query-id"]: str(r["corpus-id"]) for r in qrels if r["score"] > 0}
        if len(gold) != sum(r["score"] > 0 for r in qrels):
            raise ValueError("Expected one labeled page per question for this revision.")
        rows = []
        for query in pq.read_table(directory / "queries").to_pylist():
            qid = query["query-id"]
            if gold[qid] not in page_ids:
                continue
            ranks = {}
            for form in ("query", "rephrase_level_3"):
                question = query[form]
                # Measure keyword search on *all* questions, including those for which hybrid selects dense.
                words = dict.fromkeys(word for word in re.findall(r"[^\W_]+", question.casefold())
                                      if len(word) > 1 and word not in _STOP_WORDS)
                expression = " OR ".join(f'"{word}"' for word in list(words)[:128])
                keywords = index.presentation_keyword_ids(store, expression) if expression else []
                ranks[f"{form}/bm25"] = labeled_rank(keywords, gold[qid])
                vector = index.embedder.embed_query(question)
                for mode in ("dense", "conditional_hybrid"):
                    settings = {"vector_retriever": {"top_k": 5, "presentation_keyword_search": mode == "conditional_hybrid"}}
                    hits = retrieve_dense(question, index, store, settings, query_vector=vector).chunks
                    ranks[f"{form}/{mode}"] = labeled_rank([c.id for c in hits], gold[qid])
            rows.append({"id": qid, "labeled_page": gold[qid], "rank_at_5": ranks})
        if not rows:
            raise ValueError("No questions reference any of the selected pages.")
        return rows
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--decks", type=int, default=4)
    parser.add_argument("--tesseract", default="tesseract")
    parser.add_argument("--ocr-workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    ocr_version = subprocess.check_output([args.tesseract, "--version"], text=True).splitlines()[0]
    chunks, decks = load_slides(args.dataset, args.decks, args.tesseract, args.ocr_workers)
    rows = evaluate(args.dataset, chunks)
    at_five = Counter(mode for row in rows for mode, rank in row["rank_at_5"].items() if rank is not None)
    print(json.dumps({"dataset": "ibm-research/REAL-MM-RAG_TechSlides_BEIR", "revision": REVISION,
                      "tesseract": ocr_version, "model": MODEL, "decks": decks, "pages": len(chunks),
                      "pages_with_empty_ocr": sum(not chunk.text for chunk in chunks), "query_families": len(rows),
                      "hit_at_5_counts": {mode: at_five[mode] for mode in rows[0]["rank_at_5"]}, "queries": rows}, indent=2))


if __name__ == "__main__":
    main()
