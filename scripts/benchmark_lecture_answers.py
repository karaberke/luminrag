"""Replay prompt-only questions through the Fast dense query handler on an exported course.

The output contains private course excerpts. Run this CLI in a fresh process for
each system and keep the rubric separate until after all responses are recorded.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import json
from pathlib import Path
from threading import Event
from time import perf_counter

from backend import main
from backend.retrieval.embedder import Embedder
from backend.workspace import Workspace, current_workspace, import_bundle


@contextmanager
def board_power(sensor):
    samples = []
    if sensor is None:
        yield samples
        return

    def sample():
        samples.append((perf_counter(), int(sensor.read_text()) / 1_000_000))

    stop = Event()

    def poll():
        while not stop.wait(0.1):
            sample()

    sample()
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(poll)
        try:
            yield samples
        finally:
            stop.set()
            worker.result()
            sample()


def run(course, prompts, output, server, options, figures, power_sensor=None):
    config = main._load_config()
    local = dict(provider="ollama", model="lecture-local", ollama_base_url=server,
                 sdk_retries=0, structured_retries=0)
    config["generator"].update(local)
    config["captioning"].update(local, answer_figures=figures)
    for section, values in options.items():
        config[section].update(values)
    with closing(Workspace("lecture-benchmark", config, Embedder(config["vector_retriever"]["model"]))) as workspace:
        import_bundle(workspace, course.read_bytes())
        token = current_workspace.set(workspace)
        try:
            record_answers(prompts, output, power_sensor)
        finally:
            current_workspace.reset(token)


def record_answers(prompts, output, power_sensor):
    cases = json.loads(prompts.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("The benchmark contains no questions.")
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Benchmark case IDs must be unique.")
    with output.open("x", encoding="utf-8") as stream:
        for case in cases:
            start = perf_counter()
            with board_power(power_sensor) as samples:
                answer = main.query(main.QueryRequest(query=case["question"], query_mode="fast", routing_mode="dense"))
            elapsed = perf_counter() - start
            if answer.reflection.verification_status == "unavailable":
                raise RuntimeError(f"Generation failed on {case['id']}")
            row = {"id": case["id"], "question": case["question"], "seconds": elapsed, **answer.model_dump()}
            if samples:
                row["gpu_board_wh"] = sum((b[0] - a[0]) * (a[1] + b[1]) / 7200 for a, b in zip(samples, samples[1:]))
            for source in answer.evidence:
                if source.quote is not None:
                    for span in [source, *source.additional_quotes]:
                        if source.text[span.quote_start:span.quote_end] != span.quote:
                            raise ValueError(f"Invalid citation offsets for {source.id}")
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("course", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:18784")
    parser.add_argument("--options", type=json.loads, default={})
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("--power-sensor", type=Path, help="Optional Linux GPU board power sensor in microwatts")
    args = parser.parse_args()
    run(args.course, args.prompts, args.output, args.server, args.options, args.figures, args.power_sensor)
