"""Build a lecture-only index and evaluate externally supplied questions locally.

python -m scripts.benchmark_lectures build --corpus lectures --index /tmp/lecture-index
python -m scripts.benchmark_lectures run --index /tmp/lecture-index --cases gold.json --output results.jsonl

Each question has an id, question, and optional references mapping source stems to
one-based slides. For a single source, deck and slides work too. Optional
evidence_norm_contains lists phrases that must appear together in a gold slide
passage. Gold answers, references and phrases never enter the generation prompt.
Output includes each returned passage id and verified quotes for manual grading.
"""

import argparse
import hashlib
import json
import re
import time
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import yaml

from backend.db.document_store import DocumentStore
from backend.generation.generator import generate
from backend.ingestion.office_processor import process_office
from backend.retrieval.embedder import Embedder
from backend.retrieval.reranker import rerank
from backend.retrieval.vector_retriever import VectorIndex, retrieve_dense


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def implementation_files():
    # Support archived source trees as well as a dirty development checkout.
    import backend

    root = Path(backend.__file__).parent
    packages = [root, *(init.parent for init in root.glob("*/__init__.py") if init.parent.name != "tests")]
    return {str(path.relative_to(root)): path for package in packages for path in sorted(package.glob("*.py"))}


def build(args, config):
    paths = sorted(args.corpus.glob("*.pptx"), key=lambda p: [
        int(part) if part.isdigit() else part for part in re.split(r"(\d+)", p.name)
    ])
    if not paths:
        raise ValueError("The corpus contains no PPTX lectures.")
    args.index.mkdir(parents=True, exist_ok=True)
    if any(args.index.iterdir()):
        raise ValueError("Choose an empty output index directory for a fresh build.")
    config.setdefault("data", {})["processed_dir"] = str((args.index / "assets").resolve())
    inventory = {}
    chunks = []
    parse_time = 0
    for path in paths:
        info = {"sha256": digest(path), "bytes": path.stat().st_size}
        start = time.perf_counter()
        try:
            parsed = process_office(path, config)
            chunks.extend(parsed)
            info.update(chunks=len(parsed), slides_indexed=len({c.metadata.get("slide_number") for c in parsed}))
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            info["error"] = str(exc)
        parse_time += time.perf_counter() - start
        inventory[path.name] = info
    (args.index / "inventory.json").write_text(json.dumps(inventory, indent=2))
    if not chunks:
        raise ValueError("Every lecture failed to yield passages. See inventory.json.")
    start = time.perf_counter()
    index = VectorIndex(Embedder(config["vector_retriever"]["model"]))
    index.build(chunks)
    index.save(args.index / "index.npy")
    with DocumentStore(args.index / "documents.sqlite") as store:
        store.save_chunks(chunks)
    summary = {"decks": len(paths), "accepted": sum("error" not in f for f in inventory.values()),
               "chunks": len(chunks), "unique_texts": len({c.text for c in chunks}),
               "parse_seconds": parse_time, "embed_and_persist_seconds": time.perf_counter() - start}
    (args.index / "profile.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("−", "-")
    return " ".join(text.split())


def evaluate(case, index, store, config, args):
    start = time.perf_counter()
    question = case["question"]
    result = retrieve_dense(question, index, store, config)
    after_dense = time.perf_counter()
    if not args.dense_only:
        result = result.model_copy(update={"chunks": rerank(question, result.chunks, config)})
    after_ranking = time.perf_counter()
    references = case.get("references", {})
    if "deck" in case:
        references = {case["deck"]: case["slides"]}
    expected_phrases = case.get("evidence_norm_contains", [])
    hits = []
    for chunk in result.chunks:
        slide = chunk.metadata.get("slide_number")
        deck = Path(chunk.metadata.get("original_filename") or chunk.source_id).stem
        ref = slide in references.get(deck, references.get(chunk.source_id, []))
        contains = all(normalized(p) in normalized(chunk.text) for p in expected_phrases)
        hits.append({"id": chunk.id, "deck": chunk.source_id, "slide": slide, "text": chunk.text,
                     "reference": ref, "evidence": (ref and contains) if expected_phrases else None})
    answer = generate(question, result, config) if args.generate else None
    return {"id": case["id"], "hits": hits, "dense_ms": 1000 * (after_dense - start),
            "rerank_ms": 1000 * (after_ranking - after_dense),
            "generate_seconds": time.perf_counter() - after_ranking if answer else None,
            "generation": answer.model_dump() if answer else None}


def run(args, config):
    cases = json.loads(args.cases.read_text())
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Question ids must be unique.")
    if args.ids:
        selected = args.ids.split(",")
        if set(selected) - set(ids):
            raise ValueError("Unknown question ids.")
        cases = [c for c in cases if c["id"] in selected]
    if args.vision_model:
        config.setdefault("captioning", {}).update(provider="ollama", model=args.vision_model,
                                                  ollama_base_url=args.vision_url or args.url)
    config.setdefault("data", {})["processed_dir"] = str((args.assets or args.index / "assets").resolve())
    if args.generate:
        config["query_mode"] = "fast"
        config["generator"].update(provider="ollama", ollama_base_url=args.url,
                                   model=args.model, structured_mode="native",
                                   max_tokens=args.max_tokens, structured_retries=0)
    index_file = args.index / "index.npy"
    db_file = args.index / "documents.sqlite"
    if not db_file.is_file():
        raise ValueError("The index directory has no documents.sqlite.")
    header = {"cases_sha256": digest(args.cases), "index_sha256": digest(index_file),
              "sidecar_sha256": digest(index_file.with_suffix(".json")), "config_sha256": digest(args.config),
              "dense_only": args.dense_only, "generation_model": args.model if args.generate else None,
              "generation_url": args.url if args.generate else None,
              "max_tokens": args.max_tokens if args.generate else None,
              "vision_model": args.vision_model, "vision_url": args.vision_url, "assets": config["data"]["processed_dir"],
              "implementation": {
                  name: digest(path) for name, path in implementation_files().items()
              }, "ids": [c["id"] for c in cases]}
    done = set()
    if args.output.exists():
        with args.output.open() as stream:
            if json.loads(stream.readline()) != header:
                raise ValueError("The checkpoint belongs to a different evaluation.")
            done = {json.loads(line)["id"] for line in stream}
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(header) + "\n")
    index = VectorIndex(Embedder(config["vector_retriever"]["model"]))
    index.load(index_file)
    with DocumentStore(db_file) as store, args.output.open("a") as stream:
        for case in cases:
            if case["id"] in done:
                continue
            row = evaluate(case, index, store, config, args)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(case["id"], flush=True)
    with args.output.open() as stream:
        next(stream)
        rows = [json.loads(line) for line in stream]
    lookup = {c["id"]: c for c in cases}
    labeled = [row for row in rows if lookup[row["id"]].get("references") or lookup[row["id"]].get("deck")]
    times = [r["dense_ms"] + r["rerank_ms"] + 1000 * (r["generate_seconds"] or 0) for r in rows]
    summary = {"questions": len(rows), "labeled_questions": len(labeled)}
    if labeled:
        for k in (1, 5):
            summary[f"reference_slide_top{k}"] = sum(any(hit["reference"] for hit in row["hits"][:k])
                                                    for row in labeled)
    if times:
        summary["p50_ms"], summary["p95_ms"] = map(float, np.percentile(times, [50, 95]))
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/llm.yaml"))
    sub = parser.add_subparsers(dest="command", required=True)
    builder = sub.add_parser("build")
    builder.add_argument("--corpus", type=Path, required=True)
    builder.add_argument("--index", type=Path, required=True)
    evaluator = sub.add_parser("run")
    evaluator.add_argument("--index", type=Path, required=True)
    evaluator.add_argument("--cases", type=Path, required=True)
    evaluator.add_argument("--output", type=Path, required=True)
    evaluator.add_argument("--ids", help="Comma-separated question ids")
    evaluator.add_argument("--dense-only", action="store_true", help="Skip cross-encoder ranking")
    evaluator.add_argument("--generate", action="store_true", help="Run the application fast-mode generator")
    evaluator.add_argument("--url", default="http://localhost:11434", help="Ollama-compatible model server")
    evaluator.add_argument("--model", help="Model served at --url")
    evaluator.add_argument("--vision-model", help="Optional model for questions about lecture figures")
    evaluator.add_argument("--vision-url", help="Vision model endpoint, defaults to --url")
    evaluator.add_argument("--assets", type=Path, help="Processed slide assets root; default: INDEX/assets")
    evaluator.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    if args.command == "run" and args.generate and not args.model:
        parser.error("--generate requires --model")
    config = yaml.safe_load(args.config.read_text())
    (build if args.command == "build" else run)(args, config)


if __name__ == "__main__":
    main()
