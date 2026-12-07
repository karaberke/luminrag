"""Measure multi-hop passage coverage in the HotpotQA distractor development set.

Download the validation Parquet from the pinned HotpotQA snapshot
(https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor).
Install pyarrow in the benchmark environment, then run
python -m scripts.benchmark_hotpot PATH_TO_PARQUET > hotpot-results.json

Only the question, candidate titles and their text reach the ranking functions.
The bridge/comparison labels stratify sampling. Annotation titles score whether
all supporting paragraphs occur within the first two or five results.
"""

import argparse
import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from backend.native import top_k_rows
from backend.retrieval.embedder import Embedder
from backend.retrieval.vector_retriever import _STOP_WORDS, _fuse_rankings
from backend.utils.models import MODEL_MANIFEST


DATASET_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
PARQUET_SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
KINDS = ("bridge", "comparison")
DEPTHS = (2, 5)


def select_cases(path, per_type, seed):
    import pyarrow.parquet as pq

    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PARQUET_SHA256:
            raise ValueError("Use the pinned HotpotQA distractor validation file.")
    table = pq.ParquetFile(path)
    ids = table.read(columns=["id", "type"]).to_pylist()
    selected = []
    for kind in KINDS:
        group = [i for i, row in enumerate(ids) if row["type"] == kind]
        group.sort(key=lambda i: hashlib.sha256(f"{seed}:{ids[i]['id']}".encode()).digest())
        if len(group) < per_type:
            raise ValueError(f"Only {len(group)} {kind} questions are available.")
        selected.extend(group[:per_type])
    columns = ["id", "type", "question", "context", "supporting_facts"]
    return table.read(columns=columns).take(sorted(selected)).to_pylist()


def rank_keywords(titles, passages, question):
    terms = dict.fromkeys(w for w in re.findall(r"[^\W_]+", question.casefold())
                          if len(w) > 1 and w not in _STOP_WORDS)
    if not terms:
        return []
    expression = " OR ".join(f'"{word}"' for word in terms)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(text, tokenize='porter unicode61')")
        db.executemany("INSERT INTO passages(rowid, text) VALUES (?, ?)", enumerate(passages))
        rows = db.execute("SELECT rowid FROM passages WHERE passages MATCH ? ORDER BY rank, rowid", (expression,))
        return [titles[i] for (i,) in rows]


def mentions(text, title):
    return re.search(r"(?<!\w)" + re.escape(title) + r"(?!\w)", text, re.IGNORECASE) is not None


def follow_title(ranking, paragraphs):
    """Move one whole-title mention in the leading passage immediately after it."""
    anchor, *others = ranking
    for i, title in enumerate(others):
        if mentions(paragraphs[anchor], title):
            return [anchor, title, *others[:i], *others[i + 1:]]
    return ranking


def evaluate(case, embedder):
    context = case["context"]
    paragraphs = {title: " ".join(s.strip() for s in sentences)
                  for title, sentences in zip(context["title"], context["sentences"], strict=True)}
    titles = sorted(paragraphs)
    passages = [f"{title}\n{paragraphs[title]}" for title in titles]
    query = case["question"]
    scores = embedder.embed(passages) @ embedder.embed_query(query)
    dense = [titles[i] for i in top_k_rows(scores, len(titles))]
    sparse = rank_keywords(titles, passages, query)
    fused = _fuse_rankings(dense, sparse, len(titles))
    graph = follow_title(fused, paragraphs)
    # A comparison that names both subjects already supplies two search anchors.
    eligible = sum(mentions(query, title) for title in titles) < 2

    gold = set(case["supporting_facts"]["title"])
    if not gold:
        raise ValueError(f"No supporting passages for {case['id']}")
    ranks = {"dense": dense, "bm25": sparse, "rrf": fused, "rrf_title_link": graph,
             "selective_title_link": graph if eligible else fused}
    return {
        "id": case["id"], "type": case["type"], "candidate_count": len(titles),
        "gold_passages": len(gold), "gold_available": len(gold & paragraphs.keys()),
        "title_link_changed": fused != graph, "eligible_for_selective_link": eligible,
        "gold_ranks": {name: [i for i, title in enumerate(ranking, 1) if title in gold]
                       for name, ranking in ranks.items()},
    }


def summarize(results):
    counts = defaultdict(dict)
    for kind in (*KINDS, "all"):
        group = [r for r in results if r["type"] == kind or kind == "all"]
        counts[kind]["questions"] = len(group)
        counts[kind]["changed_by_title_link"] = sum(r["title_link_changed"] for r in group)
        counts[kind]["eligible_for_selective_link"] = sum(r["eligible_for_selective_link"] for r in group)
        counts[kind]["changed_by_selective_link"] = sum(r["eligible_for_selective_link"] and r["title_link_changed"]
                                                        for r in group)
        counts[kind]["missing_gold_from_candidate_pool"] = sum(r["gold_available"] < r["gold_passages"] for r in group)
        for k in DEPTHS:
            hits_by_method = {
                method: {r["id"] for r in group
                         if sum(rank <= k for rank in r["gold_ranks"][method]) == r["gold_passages"]}
                for method in group[0]["gold_ranks"]
            }
            fused_hits = hits_by_method["rrf"]
            for method, hits in hits_by_method.items():
                metrics = counts[kind].setdefault(method, {})
                metrics[f"all_gold_at_{k}"] = len(hits)
                metrics[f"gained_vs_rrf_at_{k}"] = len(hits - fused_hits)
                metrics[f"lost_vs_rrf_at_{k}"] = len(fused_hits - hits)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--per-type", type=int, default=100)
    parser.add_argument("--seed", default="luminrag-v1")
    args = parser.parse_args()
    if args.per_type < 1:
        parser.error("--per-type must be positive.")
    cases = select_cases(args.parquet, args.per_type, args.seed)
    embedder = Embedder()
    results = [evaluate(case, embedder) for case in cases]
    print(json.dumps({"dataset_revision": DATASET_REVISION, "parquet_sha256": PARQUET_SHA256,
                      "seed": args.seed, "per_type": args.per_type, "model": embedder.model_name,
                      "model_revision": MODEL_MANIFEST[embedder.model_name]["revision"],
                      "summary": summarize(results), "questions": results}, indent=2))


if __name__ == "__main__":
    main()
