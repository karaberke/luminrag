"""Measure the local retrieval and ranking stages with the pinned ONNX models.

Run from the repository root with python -m scripts.benchmark_questions.
The fixture lives in a temporary workspace. No generation provider is called.
"""

import argparse
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path

from backend.db.document_store import DocumentStore
from backend.graph.graph_builder import GraphBuilder
from backend.retrieval.embedder import Embedder
from backend.retrieval.graph_retriever import warm_up
from backend.retrieval.reranker import rerank
from backend.retrieval.vector_retriever import VectorIndex
from backend.schemas import Chunk
from backend.self_rag.multi_hop_reasoner import retrieve_for_mode

PASSAGES = (
    "A solar cell converts light into electricity.",
    "A battery stores energy through reversible chemical reactions.",
    "A turbine extracts mechanical energy from moving air.",
    "A heat pump moves thermal energy between reservoirs.",
)
QUESTIONS = {
    "dense": "What does a battery store?",
    "graph": "How does a solar cell use light?",
    "hybrid": "Compare the ways the four documents describe energy conversion.",
}


def measure(fn):
    wall = time.perf_counter()
    cpu = time.process_time()
    result = fn()
    return result, (time.perf_counter() - wall) * 1000, (time.process_time() - cpu) * 1000


def benchmark(root, runs):
    embedder = Embedder()
    builder = GraphBuilder(root / "concepts.json", load_existing=False)
    chunks = []
    for source, sentence in enumerate(PASSAGES):
        ids = []
        for section in range(12):
            repeats = (1, 6, 42, 2, 25, 9)[section % 6]
            chunk_id = f"{source}-{section}"
            chunks.append(Chunk(id=chunk_id, source_id=str(source), modality="pdf",
                                text=f"Section {section + 1}. " + " ".join([sentence] * repeats)))
            ids.append(chunk_id)
        builder.graph.add_node(str(source), name=sentence, node_type="topic", source_ids=ids)
    index = VectorIndex(embedder)
    index.build(chunks)
    warm_up(builder.graph, embedder)
    config = {"vector_retriever": {"top_k": 5}, "graph_retriever": {"top_k_anchors": 4}}
    output = {}
    with DocumentStore(root / "chunks.db") as store:
        store.save_chunks(chunks)
        for mode, question in QUESTIONS.items():
            times = []
            for run in range(runs + 1):
                found, wall, cpu = measure(lambda: retrieve_for_mode(question, mode, index, builder, store, embedder, config))
                ranked, rank_wall, rank_cpu = measure(lambda: rerank(question, found.chunks, {}))
                if run:
                    times.append((wall, cpu, rank_wall, rank_cpu))
            metrics = ("retrieve_ms", "retrieve_cpu_ms", "rank_ms", "rank_cpu_ms")
            evidence = [(c.id, c.metadata["relevancy_score"]) for c in ranked]
            output[mode] = {
                **dict(zip(metrics, (round(statistics.median(v), 2) for v in zip(*times)))),
                "candidates": len(ranked), "top_chunk_ids": [c.id for c in ranked[:5]],
                "sources": len({c.source_id for c in ranked}),
                "ranking_sha256": hashlib.sha256(json.dumps(evidence).encode()).hexdigest(),
            }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5, help="timed runs per mode, following one warmup")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    with tempfile.TemporaryDirectory() as temp:
        print(json.dumps(benchmark(Path(temp), args.runs), indent=2))
