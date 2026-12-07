"""Cache the pinned retrieval weights selected for this image."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.utils.models import pinned_model_path
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Self-host retrieval configuration.")
    args = parser.parse_args()
    model_name = "BAAI/bge-small-en-v1.5"
    if args.config:
        import yaml
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        model_name = config.get("vector_retriever", {}).get("model", model_name)
    cache = os.environ.get("FASTEMBED_CACHE_PATH", "/opt/models")
    threads = min(8, max(1, int(os.getenv("LUMIN_MODEL_THREADS", "2"))))
    snapshot = pinned_model_path(model_name, cache)
    if model_name != "intfloat/e5-small-v2":
        TextEmbedding(model_name=model_name, cache_dir=cache, threads=threads, specific_model_path=str(snapshot))
    TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2", cache_dir=cache, threads=threads,
                     specific_model_path=str(pinned_model_path("Xenova/ms-marco-MiniLM-L-6-v2", cache)))


if __name__ == "__main__":
    main()
