"""Run the local Fast reader with two equal-budget CLAPNQ evidence selectors.

Start an OpenAI-compatible llama.cpp server on loopback as described in
docs/public-rag-benchmarks.md. The two input files are the original dev splits.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from backend.generation.generator import generate
from backend.schemas import Chunk, RetrievalResult
from scripts.benchmark_clapnq import DATA_SHA256, pack, ranked_selection

UNANSWERABLE_SHA256 = "a04f4fd625a68a521663d4c0e2b54c74c8067459adcb973a6111602fa54faaac"
BUDGET = 600


def sample(path, digest, count):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected CLAPNQ file: {path}")
    cases = [json.loads(line) for line in data.splitlines()]
    eligible = [c for c in cases if len(" ".join(c["passages"][0]["sentences"])) > BUDGET]
    eligible.sort(key=lambda c: hashlib.sha256(f"clapnq-reader-v1:{c['id']}".encode()).digest())
    if not 1 <= count <= len(eligible):
        raise ValueError(f"Requested sample must be between 1 and {len(eligible)}.")
    return eligible[:count]


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    cases = sample(args.answerable, DATA_SHA256, args.per_class)
    cases += sample(args.unanswerable, UNANSWERABLE_SHA256, args.per_class)
    rng = random.Random(3179)
    rng.shuffle(cases)
    config = {
        "query_mode": "fast",
        "generator": {
            "provider": "ollama", "model": "lecture-local", "ollama_base_url": "http://127.0.0.1:18784",
            "sdk_retries": 0, "structured_retries": 0, "max_context_chars": 4000, "max_tokens": 1024,
        },
        "captioning": {"answer_figures": False},
    }
    key = {}
    review = []
    for case in cases:
        question = case["input"]
        sentences = case["passages"][0]["sentences"]
        arms = [("ordered", pack(sentences, BUDGET)), ("ranked", ranked_selection(question, sentences, BUDGET))]
        rng.shuffle(arms)
        for arm, selected in arms:
            passage = " ".join(selected)
            chunk = Chunk(text=passage, id="passage", source_id="document", modality="note")
            retrieval = RetrievalResult(chunks=[chunk], subgraph=[], routing_mode="dense")
            start = time.perf_counter()
            result = generate(question, retrieval, config)
            elapsed = time.perf_counter() - start
            if result.reflection.verification_status == "unavailable":
                raise RuntimeError(f"Local generation unavailable for case {case['id']}.")
            row_id = f"{rng.getrandbits(64):016x}"
            key[row_id] = {"id": case["id"], "arm": arm, "seconds": round(elapsed, 3)}
            references = [a["answer"] for a in case["output"] if a["answer"] and not a["meta"]["skip"]]
            review.append({
                "row": row_id, "question": question, "references": references, "shown_passage": passage,
                "answer": result.answer, "verified_quotes": [c.quote for c in result.citations],
            })
    rng.shuffle(review)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in (("reader-blind", review), ("reader-key", key)):
        (args.output / f"{name}.json").write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answerable", type=Path)
    parser.add_argument("unanswerable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-class", type=int, default=8)
    run(parser.parse_args())
