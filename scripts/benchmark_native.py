"""Compare the original NumPy top-k selection with the Rust path used by vector search.

From the repository root, run:
    cargo build --manifest-path native/Cargo.toml --release --locked --offline
    python -m scripts.benchmark_native --rows 5000 100000 --k 5 100

Both implementations rank the same seeded float32 scores. Timings cover row
selection after scoring, including the Python-to-Rust call and output allocation.
"""

import argparse
import json
import statistics
import timeit
from functools import partial

import numpy as np

from backend import native


def original_top_k(scores, k):
    positions = np.argpartition(-scores, k - 1)[:k]
    return positions[np.lexsort((positions, -scores[positions]))]


def compare(scores, k, runs, iterations):
    np.testing.assert_array_equal(native.top_k_rows(scores, k), original_top_k(scores, k))
    methods = {
        "numpy": timeit.Timer(partial(original_top_k, scores, k)),
        "rust": timeit.Timer(partial(native.top_k_rows, scores, k)),
    }
    samples = {name: [] for name in methods}
    for run in range(runs):
        for name in (methods if run % 2 == 0 else reversed(methods)):
            elapsed = methods[name].timeit(number=iterations)
            samples[name].append(elapsed * 1_000_000 / iterations)
    numpy_us = statistics.median(samples["numpy"])
    rust_us = statistics.median(samples["rust"])
    return {
        "rows": len(scores), "k": k, "identical_ordered_rows": True,
        "numpy_median_us": round(numpy_us, 2), "rust_median_us": round(rust_us, 2),
        "speedup": round(numpy_us / rust_us, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, nargs="+", default=[250, 5000, 20000, 100000])
    parser.add_argument("--k", type=int, nargs="+", default=[5])
    parser.add_argument("--runs", type=int, default=7, help="timed batches per method")
    parser.add_argument("--iterations", type=int, default=100, help="calls per timed batch")
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    if min(args.runs, args.iterations, *args.k) < 1 or max(args.k) > min(args.rows):
        parser.error("runs, iterations and k must be positive, and every k must fit every row count")
    if args.seed < 0 or max(args.rows) > 2**24:
        parser.error("use a nonnegative seed and at most 2**24 rows for distinct float32 scores")
    if native._library is None:
        parser.error("build the native library with the Cargo command in --help")

    results = []
    for rows in args.rows:
        # Distinct scores give the legacy argpartition a single correct set at the cutoff.
        scores = np.linspace(-1, 1, rows, dtype=np.float32)
        np.random.default_rng(args.seed).shuffle(scores)
        for k in args.k:
            results.append(compare(scores, k, args.runs, args.iterations))
    print(json.dumps({"numpy_version": np.__version__, "seed": args.seed, "runs": args.runs,
                      "iterations": args.iterations, "results": results}, indent=2))


if __name__ == "__main__":
    main()
