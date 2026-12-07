"""Compare an optional conversation-aware keyword retry on IBM MTRAG-UN.

Usage: python -m scripts.benchmark_mtrag_retry cloud.jsonl.zip reference.jsonl cloud.tsv
"""

import argparse
import csv
import hashlib
import json
import re
import sqlite3
import statistics
import zipfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from time import perf_counter

from backend.retrieval.vector_retriever import _STOP_WORDS

TASKS_SHA256 = "68053f709c928570718fd2c88455eccf974746f5bfa2206d7fd39b969acb21d4"
CORPORA = {
    "cloud": ("ibmcloud", "a0c5427013c65556aeddfdc246dd6068f3a7fad08ce6ae7adddaa9e87aae246d",
              "4c9e5903b0c1a702ade78f3f3bb826712614d31095f40c91121a214de6d248bf"),
    "govt": ("govt", "09adcc5a1a8d11e362c66d7dbf0ef2ea338df4327d655102bf91ea8e258399f6",
             "59903b16cbd28bd62910b1cde7dc325320a989f02f50c150c7a4ef3e96bdc691"),
    "fiqa": ("fiqa", "59f7cf5b043abe007fdb6521eb281bf055524de4376466e9cb4808466e761ee9",
             "8a224221b72f4b93b5c068be5f7cfff668d50ecf6ec4971ef22f2f183ef54c21"),
    "clapnq": ("clapnq", "3f4bd79341b176070a83b6281bf380d7d6958270c137913f7377121b85a0747e",
               "880a583ceaaea10f55eafa02f1a3964a12d48ec06fe396861277dedd2c5c892c"),
}
REFERENTIAL = re.compile(r"\b(?:it|its|they|them|this|that|these|those|there)\b", re.I)


def terms(text):
    return list(dict.fromkeys(w for w in re.findall(r"[^\W_]+", text.casefold())
                              if len(w) > 1 and w not in _STOP_WORDS))


def lookup(db, words):
    expression = " OR ".join(f'"{w}"' for w in words[:64])
    if not expression:
        return []
    return db.execute("SELECT pid, text FROM passages WHERE passages MATCH ? ORDER BY rank, rowid LIMIT 5",
                      (expression,)).fetchall()


def retrieve(db, turns):
    questions = [turn["text"] for turn in turns if turn["speaker"] == "user"]
    query = questions[-1]
    current = terms(query)
    initial = lookup(db, current)
    if len(questions) == 1 or (len(current) > 4 and not REFERENTIAL.search(query)):
        return initial, initial, False
    anchors = [w for w in terms(questions[-2]) if w not in current][:8]
    leading = set(terms(initial[0][1])) if initial else set()
    if len(leading.intersection(anchors)) >= min(2, len(anchors)):
        return initial, initial, False
    return initial, lookup(db, current + anchors), True


def run(corpus, tasks, judgments, domain):
    collection, corpus_sha, qrels_sha = CORPORA[domain]
    for path, expected in ((corpus, corpus_sha), (tasks, TASKS_SHA256), (judgments, qrels_sha)):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Expected pinned MTRAG-UN data for {path.name}")
    gold = defaultdict(set)
    with judgments.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if int(row["score"]) > 0:
                gold[row["query-id"]].add(row["corpus-id"])
    counts = Counter()
    elapsed = []
    with closing(sqlite3.connect("")) as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(pid UNINDEXED, text, tokenize='porter unicode61')")
        with zipfile.ZipFile(corpus) as archive, archive.open(f"{domain}.jsonl") as lines:
            rows = (json.loads(line) for line in lines)
            db.executemany("INSERT INTO passages(pid,text) VALUES (?,?)", ((r["_id"], r["text"]) for r in rows))
        counts["corpus_passages"] = db.execute("SELECT count(*) FROM passages").fetchone()[0]
        for line in tasks.read_text().splitlines():
            case = json.loads(line)
            if case["Collection"] != collection:
                continue
            start = perf_counter()
            initial, final, retried = retrieve(db, case["input"])
            elapsed.append((perf_counter() - start) * 1000)
            counts["tasks"] += 1
            counts["retries"] += retried
            required = gold.get(case["task_id"])
            if not required:
                counts["retries_without_labeled_evidence"] += retried
                continue
            counts["scored"] += 1
            counts["all_gold_can_fit_in_five"] += len(required) <= 5
            counts["retries_on_scored"] += retried
            initial_ids = [pid for pid, _ in initial]
            final_ids = [pid for pid, _ in final]
            retained = list(dict.fromkeys(initial_ids[:2] + final_ids + initial_ids))[:5]
            hits = [required.intersection(ids) for ids in (initial_ids, final_ids, retained)]
            for arm, hit in zip(("initial", "selective", "retain_two"), hits, strict=True):
                counts[f"{arm}_any_gold_at_5"] += bool(hit)
                counts[f"{arm}_all_gold_at_5"] += hit == required
            counts["any_gained"] += bool(hits[1]) and not hits[0]
            counts["any_lost"] += bool(hits[0]) and not hits[1]
        if counts["scored"] != len(gold):
            raise ValueError("Expected every judged query in this collection to be scored.")
    return {"domain": domain, **counts, "local_retrieval_median_ms_including_retries": round(statistics.median(elapsed), 2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("judgments", type=Path)
    parser.add_argument("--domain", choices=CORPORA, default="cloud")
    args = parser.parse_args()
    print(json.dumps(run(args.corpus, args.tasks, args.judgments, args.domain), indent=2))
