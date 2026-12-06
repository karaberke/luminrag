"""Benchmark cold ingestion, an identical reupload, and a one-heading edit.

Run with python -m scripts.benchmark_ingestion [--runs 5] [--unique]. Uses a
temporary workspace and the pinned CPU embedding model. Set FASTEMBED_CACHE_PATH
to reuse an existing model cache, or allow the public model download into the
temporary directory. The graph language provider is a deterministic fixture.
"""

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

OBSERVATION = (
    "The instrument records seawater temperature at a fixed depth. Compare the observations "
    "made during the morning and evening casts. Record the reading and unit before explaining the change."
)


def write_documents(root, unique):
    import pymupdf

    files = []
    for doc in range(3):
        sections = [f"## Calibration procedure {i:02}\n\n{OBSERVATION} Every instrument uses calibration protocol {i:02}."
                    for i in range(12)]
        if unique:
            sections = [f"{section} Deployment site {doc}." for section in sections]
        sections.extend(f"## Field report {doc} {i:02}\n\n{OBSERVATION} Site {doc} deployed the recorder at station {i:02}."
                        for i in range(8))
        path = root / f"course-{doc}.md"
        path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
        files.append(path)
    pdf = root / "field-notes.pdf"
    with pymupdf.open() as document:
        for i in range(4):
            page = document.new_page()
            page.insert_text((40, 48), f"Field report {i + 1}", fontsize=18)
            page.insert_textbox(pymupdf.Rect(40, 70, 550, 510), f"Passage {i + 1} about the coast. " + OBSERVATION, fontsize=11)
        document.save(pdf)
    return [*files, pdf]


def classify(prompt, options, schema, **kwargs):
    source, _ = json.JSONDecoder().raw_decode(prompt[prompt.index('{"document":'):])
    return schema.model_validate({
        "topics": [{"name": "Oceanography", "summary": "Studying the ocean."}],
        "subtopics": [{"name": "Observations", "summary": "Interpreting observations.", "topic": 0}],
        "contents": [{"key": "measurement", "title": "Measurement", "kind": "definition", "subtopic": 0,
                      "summary": "A measurement is an observation of a physical quantity.", "primary_source": 0}],
        "passage_cards": ";".join(f"p{i}:measurement" for i in range(len(source["passages"]))), "complete": True,
    })


def cpu_seconds():
    times = os.times()
    return time.process_time() + times.children_user + times.children_system


def ingest(workspace, files, label):
    from backend import main
    from backend.graph import chunk_extractor
    from backend.utils.state import current_epoch
    from backend.utils.uploads import StagedFile, new_job_staging_dir, source_identity, staged_path

    directory = new_job_staging_dir(workspace.staging_dir, label)
    staged = []
    for i, path in enumerate(files):
        dest = staged_path(directory, i, path.name)
        shutil.copyfile(path, dest)
        staged.append(StagedFile(dest, path.name, path.name, source_identity(path.name)))
    job = main.IngestJob(job_id=label)
    model = workspace.embedder._model
    with patch.object(model, "embed", wraps=model.embed) as embed, patch.object(chunk_extractor, "structured", side_effect=classify) as provider:
        start, cpu = time.perf_counter(), cpu_seconds()
        asyncio.run(main.IngestAttempt(job, staged, current_epoch(), directory).run_queued())
        elapsed, consumed = time.perf_counter() - start, cpu_seconds() - cpu
    if job.status != "done":
        raise RuntimeError(f"Ingest ended in {job.status!r}: {job.error}")
    chunks = workspace.store.get_all_chunks()
    ids = {chunk.id for chunk in chunks}
    assert set(workspace.vector_index.chunk_ids) == ids and len(ids) == len(chunks)
    assert all(set(attrs.get("source_ids", [])) <= ids for _, attrs in workspace.graph_builder.graph.nodes(data=True))
    source_rows = sorted((c.id, c.source_id, c.text, c.metadata.get("page_start")) for c in chunks)
    return {
        "documents": len(files), "chunks_in_workspace": len(chunks),
        "elapsed_ms": 1000 * elapsed, "cpu_seconds": consumed,
        "ms_per_document": 1000 * elapsed / len(files), "cpu_seconds_per_document": consumed / len(files),
        "embedding_inputs_including_graph": sum(len(call.args[0]) for call in embed.call_args_list),
        "provider_calls": provider.call_count,
        "passages_sha256": hashlib.sha256(json.dumps(source_rows).encode()).hexdigest(),
        "vectors_sha256": hashlib.sha256(workspace.vector_index.embeddings.tobytes()).hexdigest(),
    }


def benchmark(root, runs, unique):
    from backend import main
    from backend.retrieval.embedder import Embedder
    from backend.workspace import Workspace, current_workspace

    embedder = Embedder()
    embedder.embed(["warm model"])
    config = main._load_config()
    config.update(graph_extraction={"mode": "compact", "max_workers": 2}, content_synthesizer={"provider": "fixture"},
                  semantic_linker={"max_candidate_pairs": 0})
    samples = {"cold": [], "identical": [], "inserted": []}
    for _ in range(runs):
        workspace = Workspace("benchmark", config, embedder, temp_parent=root)
        token = current_workspace.set(workspace)
        try:
            files = write_documents(workspace.root, unique)
            samples["cold"].append(ingest(workspace, files, "cold"))
            samples["identical"].append(ingest(workspace, files[:1], "identical"))
            original = files[0].read_text(encoding="utf-8")
            files[0].write_text(f"## New introductory observation\n\n{OBSERVATION} Additional oceanographic evidence.\n\n{original}", encoding="utf-8")
            samples["inserted"].append(ingest(workspace, files[:1], "inserted"))
        finally:
            current_workspace.reset(token)
            workspace.close()
    results = {}
    for stage, rows in samples.items():
        result = dict(rows[0])
        for key in result:
            if key.endswith("_ms") or "per_document" in key or key == "cpu_seconds":
                result[key] = round(statistics.median(row[key] for row in rows), 4)
            elif any(row[key] != result[key] for row in rows):
                raise RuntimeError(f"{stage} produced inconsistent {key}")
        results[stage] = result
    return {"runs": runs, "fixture": "unique" if unique else "shared passages", "stages": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--unique", action="store_true", help="use distinct text in every passage as a control")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    with tempfile.TemporaryDirectory(prefix="lumin-ingest-benchmark-") as directory:
        root = Path(directory)
        os.environ.update(LUMINRAG_DATA_DIR=str(root / "data"), LUMIN_HOSTED="0")
        os.environ.setdefault("FASTEMBED_CACHE_PATH", str(root / "models"))
        print(json.dumps(benchmark(root, args.runs, args.unique), indent=2))
