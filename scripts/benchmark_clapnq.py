"""Measure source evidence retained when compressing a known CLAPNQ passage.

Run with python -m scripts.benchmark_clapnq <clapnq_dev_answerable.jsonl>.
The input SHA pins the public development release. Only the scorer sees annotations.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from time import perf_counter

from backend.retrieval.reranker import rerank
from backend.schemas import Chunk

DATA_SHA256 = "3eefef4a3d4e34c0f7d2c2eceb9bde263bf43ee8edac1b4fe8d74f8b6a0bdfbe"
MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def pack(sentences, budget, order=None):
    selected = []
    if order is None:
        order = range(len(sentences))
    for index in order:
        cost = len(sentences[index]) + bool(selected)
        if cost <= budget:
            selected.append(index)
            budget -= cost
    return [sentences[i] for i in sorted(selected)]


def ranked_selection(question, sentences, budget):
    chunks = [Chunk(id=str(i), text=s, source_id="passage", modality="note") for i, s in enumerate(sentences)]
    scored = rerank(question, chunks, {"reranker": {"model": MODEL}})
    if len(scored) != len(chunks) or any("relevancy_score" not in c.metadata for c in scored):
        raise RuntimeError("Cross-encoder unavailable.")
    return pack(sentences, budget, [int(c.id) for c in scored])


def run(path, budget):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DATA_SHA256:
        raise ValueError("Expected the pinned CLAPNQ answerable development file.")
    rows = []
    skipped = 0
    for raw in data.splitlines():
        case = json.loads(raw)
        sentences = case["passages"][0]["sentences"]
        references = [set(a["selected_sentences"]) for a in case["output"]
                      if a["selected_sentences"] and not a["meta"]["skip"]]
        if not references:
            skipped += 1
            continue
        if any(not ref.issubset(sentences) for ref in references):
            raise ValueError(f"Unmatched reference in {case['id']}")

        start = perf_counter()
        ordered = pack(sentences, budget)
        full = len(ordered) == len(sentences)
        if full:
            ranked = ordered
        else:
            ranked = ranked_selection(case["input"], sentences, budget)
        elapsed = perf_counter() - start
        rows.append({
            "full": full,
            "ordered": any(ref.issubset(ordered) for ref in references),
            "ranked": any(ref.issubset(ranked) for ref in references),
            "oracle": any(sum(map(len, ref)) + len(ref) - 1 <= budget for ref in references),
            "ms": elapsed * 1000,
        })

    compressed = [r for r in rows if not r["full"]]
    return {
        "dataset_sha256": DATA_SHA256,
        "model": MODEL,
        "budget_chars_including_spaces": budget,
        "scored": len(rows),
        "skipped_without_evidence": skipped,
        "compressed": len(compressed),
        "all_evidence_retained": {arm: sum(r[arm] for r in rows) for arm in ("ordered", "ranked", "oracle")},
        "gained_by_ranking": sum(r["ranked"] and not r["ordered"] for r in rows),
        "lost_by_ranking": sum(r["ordered"] and not r["ranked"] for r in rows),
        "selection_median_ms_when_compressed": (
            round(statistics.median(r["ms"] for r in compressed), 2) if compressed else None
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--budget", type=int, default=600, help="Characters per passage (default 600)")
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be positive")
    print(json.dumps(run(args.data, args.budget), indent=2))
