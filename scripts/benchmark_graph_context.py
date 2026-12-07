"""Compare BM25 and transcript-neighbor expansion on the original QMSum test split.

Run with python3 -m scripts.benchmark_graph_context. Use --data for an offline copy
of the pinned test.jsonl. The output contains aggregate retrieval metrics only.
"""

import argparse
import hashlib
import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from urllib.request import urlopen


REVISION = "83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e"
URL = f"https://raw.githubusercontent.com/Yale-LILY/QMSum/{REVISION}/data/ALL/jsonl/test.jsonl"
SHA256 = "6bcd428211260ad2efae3af76cbaf6a7f5ae4bb5e1e59c45a4b8e89539cb9208"
WORDS = 96
PASSAGES = 5
ANCHORS = 3


def index_meeting(db, turns):
    db.execute("CREATE VIRTUAL TABLE passages USING fts5(text, tokenize='porter unicode61')")
    words = [(word, turn_id) for turn_id, turn in enumerate(turns) for word in turn["content"].split()]
    turn_counts = []
    for offset in range(0, len(words), WORDS):
        window = words[offset:offset + WORDS]
        counts = Counter(turn for _, turn in window)
        speakers = dict.fromkeys(turns[turn]["speaker"] for turn in counts)
        text = " ".join([*speakers, *(word for word, _ in window)])
        db.execute("INSERT INTO passages(rowid, text) VALUES (?, ?)", (len(turn_counts), text))
        turn_counts.append(counts)
    return turn_counts


def rank_passages(db, query, passage_count):
    terms = dict.fromkeys(re.findall(r"[^\W_]+", query.casefold()))
    expression = " OR ".join(f'"{term}"' for term in terms)
    matched = [row[0] for row in db.execute(
        "SELECT rowid FROM passages WHERE passages MATCH ? ORDER BY rank, rowid", (expression,)
    )] if expression else []
    # Both arms use the same chronological tiebreak for passages without a matching term.
    matched_set = set(matched)
    return matched + [index for index in range(passage_count) if index not in matched_set]


def with_neighbors(ranking):
    anchors = ranking[:ANCHORS]
    neighbor_weight = Counter()
    for rank, index in enumerate(anchors, start=1):
        for neighbor in (index - 1, index + 1):
            if 0 <= neighbor < len(ranking) and neighbor not in anchors:
                neighbor_weight[neighbor] += 1 / rank
    # Iterating in lexical rank order preserves the BM25 order for equal edge weights.
    remaining = [index for index in ranking if index not in anchors]
    remaining.sort(key=lambda index: neighbor_weight[index], reverse=True)
    return (anchors + remaining)[:PASSAGES]


def score(selected, reference_ranges, counts, total_by_turn):
    selected_by_turn = Counter()
    for index in selected:
        selected_by_turn.update(counts[index])
    spans = [range(int(start), int(end) + 1) for start, end in reference_ranges]
    touched_all = all(any(selected_by_turn[turn] for turn in span) for span in spans)
    relevant = set().union(*spans)
    covered = sum(selected_by_turn[turn] for turn in relevant)
    return {
        "hit_every_labeled_span": int(touched_all),
        "reference_word_recall": covered / sum(total_by_turn[i] for i in relevant),
        "retrieved_word_precision": covered / selected_by_turn.total(),
    }


def summarize(pairs):
    result = {"questions": len(pairs)}
    for i, arm in enumerate(("bm25", "bm25_plus_neighbors")):
        result[arm] = {
            "hit_every_labeled_span": sum(pair[i]["hit_every_labeled_span"] for pair in pairs),
            **{metric: round(statistics.mean(pair[i][metric] for pair in pairs), 4)
               for metric in ("reference_word_recall", "retrieved_word_precision")},
        }
    delta = [graph["reference_word_recall"] - base["reference_word_recall"] for base, graph in pairs]
    result["paired_word_recall"] = {
        "improved": sum(v > 0 for v in delta), "unchanged": delta.count(0), "worsened": sum(v < 0 for v in delta),
    }
    return result


def benchmark(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("QMSum checksum differs from the pinned test split")
    groups = defaultdict(list)
    meetings = [json.loads(line) for line in data.splitlines()]
    total_passages = 0
    for meeting in meetings:
        with closing(sqlite3.connect(":memory:")) as db:
            counts = index_meeting(db, meeting["meeting_transcripts"])
            total_passages += len(counts)
            total_by_turn = Counter()
            for part in counts:
                total_by_turn.update(part)
            for question in meeting["specific_query_list"]:
                ranking = rank_passages(db, question["query"], len(counts))
                predictions = (ranking[:PASSAGES], with_neighbors(ranking))
                spans = question["relevant_text_span"]
                pair = [score(ids, spans, counts, total_by_turn) for ids in predictions]
                groups["all"].append(pair)
                groups["single_span" if len(spans) == 1 else "multiple_spans"].append(pair)
    return {
        "dataset": "QMSum ALL test, within the supplied meeting",
        "revision": REVISION, "sha256": SHA256, "meetings": len(meetings),
        "passages": total_passages, "transcript_words_per_passage": WORDS,
        "passages_per_arm": PASSAGES, "bm25_anchors_for_expansion": ANCHORS,
        "unscored_general_queries": sum(len(meeting["general_query_list"]) for meeting in meetings),
        "results": {name: summarize(pairs) for name, pairs in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="local QMSum data/ALL/jsonl/test.jsonl")
    args = parser.parse_args()
    if args.data:
        data = args.data.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read()
    print(json.dumps(benchmark(data), indent=2))
