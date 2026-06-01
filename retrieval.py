"""Module 8 — Applied Lab: Vector Retrieval.

Implement BM25, dense, and hybrid retrievers against a Weaviate index of the
CQADupStack + Stack Exchange technical-Q&A corpus, then evaluate all three on
the bundled 60-pair labeled set.

Methodology (canonical — autograder enforces):
- recall@k: gold_doc_id in top_k_returned_ids; mean over all queries.
- MRR: 1-indexed position of gold_doc_id in returned list of length 10;
  1/rank if found, 0 if not; mean over all queries.
- Hybrid alpha: 0.5 for the base assignment.
- Top-k for retrieval calls during evaluation: k=10; recall@5 is the top-5
  slice of those 10. One retrieval call per query.
"""

import json
from typing import Callable

import weaviate

CLASS_NAME = "Post"


def create_schema(client: weaviate.Client) -> None:
    """Create the Post class in Weaviate.

    Properties:
      - doc_id (text, filterable): globally-unique "{subset}:{post_id}"
      - subset (text, filterable): one of "programmers" / "webmasters" / "android"
      - title (text, BM25-indexed)
      - question_text (text, BM25-indexed)
      - answer_text (text, BM25-indexed)
      - text (text, stored — NOT BM25-indexed; double-counts otherwise)

    Class-level config:
      - vectorizer: "none" (we supply vectors externally)
      - vectorIndexConfig: {"distance": "cosine"}

    If the class already exists, delete it first (so re-running create_schema
    on an existing index is idempotent).
    """
    # Delete the class if it already exists (idempotent re-runs)
    existing_classes = [
        c["class"] for c in client.schema.get().get("classes", [])
    ]
    if CLASS_NAME in existing_classes:
        client.schema.delete_class(CLASS_NAME)

    class_def = {
        "class": CLASS_NAME,
        "vectorizer": "none",
        "vectorIndexConfig": {
            "distance": "cosine",
        },
        "properties": [
            {
                "name": "doc_id",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field",
            },
            {
                "name": "subset",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": True,
                "tokenization": "field",
            },
            {
                "name": "title",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "question_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "answer_text",
                "dataType": ["text"],
                "indexSearchable": True,
                "indexFilterable": False,
                "tokenization": "word",
            },
            {
                "name": "text",
                "dataType": ["text"],
                "indexSearchable": False,
                "indexFilterable": False,
                "tokenization": "word",
            },
        ],
    }

    client.schema.create_class(class_def)


def index_corpus(client: weaviate.Client, corpus_path: str, embedder) -> int:
    """Embed and ingest the corpus into the Post class.

    For each line in `corpus_path` (JSONL, one document per line):
      - Embed `row["text"]` with `embedder.encode(...)` (returns a numpy array)
      - Add a Weaviate object with vector=qv.tolist() and all 6 properties
        populated from the row.

    Uses client.batch for efficiency.

    Returns the count of ingested objects.
    """
    # Load all rows from the JSONL corpus
    rows = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    # Batch-encode all text fields for efficiency
    texts = [row["text"] for row in rows]
    vectors = embedder.encode(texts, batch_size=64, show_progress_bar=True)

    # Ingest into Weaviate using the batch context manager
    count = 0
    client.batch.configure(batch_size=100)
    with client.batch as batch:
        for row, vec in zip(rows, vectors):
            properties = {
                "doc_id":        row["id"],
                "subset":        row["subset"],
                "title":         row.get("title", ""),
                "question_text": row.get("question_text", ""),
                "answer_text":   row.get("answer_text", ""),
                "text":          row.get("text", ""),
            }
            batch.add_data_object(
                data_object=properties,
                class_name=CLASS_NAME,
                vector=vec.tolist(),
            )
            count += 1

    return count


def bm25_search(client: weaviate.Client, query: str, k: int) -> list[str]:
    """BM25 retrieval over title, question_text, and answer_text.

    Returns an ordered list of doc_id strings, length <= k.
    """
    response = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_bm25(query=query, properties=["title", "question_text", "answer_text"])
        .with_limit(k)
        .do()
    )

    hits = response.get("data", {}).get("Get", {}).get(CLASS_NAME, []) or []
    return [hit["doc_id"] for hit in hits]


def dense_search(client: weaviate.Client, query: str, k: int, embedder) -> list[str]:
    """Dense retrieval via cosine nearest-neighbour search.

    Embeds the query with the same model used at ingest time and returns
    an ordered list of doc_id strings, length <= k.
    """
    qv = embedder.encode(query).tolist()

    response = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_near_vector({"vector": qv})
        .with_limit(k)
        .do()
    )

    hits = response.get("data", {}).get("Get", {}).get(CLASS_NAME, []) or []
    return [hit["doc_id"] for hit in hits]


def hybrid_search(
    client: weaviate.Client,
    query: str,
    k: int,
    embedder,
    alpha: float = 0.5,
) -> list[str]:
    """Hybrid retrieval (BM25 + vector) with a configurable alpha blend.

    alpha=0.0  → pure BM25 (use bm25_search instead for reliability)
    alpha=1.0  → pure vector (use dense_search instead for reliability)
    alpha=0.5  → equal blend (canonical default for the base assignment)

    Returns an ordered list of doc_id strings, length <= k.
    """
    qv = embedder.encode(query).tolist()

    response = (
        client.query
        .get(CLASS_NAME, ["doc_id"])
        .with_hybrid(query=query, vector=qv, alpha=alpha)
        .with_limit(k)
        .do()
    )

    hits = response.get("data", {}).get("Get", {}).get(CLASS_NAME, []) or []
    return [hit["doc_id"] for hit in hits]


def evaluate_retriever(
    eval_path: str,
    search_fn: Callable,
    k_values: tuple = (5, 10),
) -> dict:
    """Evaluate a retriever against the 60-pair labeled set.

    For each (query, gold_doc_id, query_type) row in eval_path:
      - Calls search_fn(query, k=max(k_values))  — ONE call per query
      - Computes hit@5 (gold in top-5 slice) and hit@10 (gold in top-10)
      - Computes MRR contribution: 1/rank (1-indexed) if gold in top-10, else 0

    Returns:
        {
          "recall@5":  <mean hit@5  over all queries>,
          "recall@10": <mean hit@10 over all queries>,
          "mrr":       <mean MRR   over all queries>,
          "by_type": {
            "factoid":      {"recall@5": ..., "recall@10": ..., "mrr": ...},
            "paraphrastic": {"recall@5": ..., "recall@10": ..., "mrr": ...},
          }
        }
    """
    k_max = max(k_values)
    k_small = min(k_values)  # 5

    # Accumulators — overall
    hits_small: list[float] = []
    hits_large: list[float] = []
    mrr_scores: list[float] = []

    # Accumulators — per query_type
    by_type: dict[str, dict[str, list[float]]] = {}

    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)

            query       = row["query"]
            gold_doc_id = row["gold_doc_id"]
            query_type  = row.get("query_type", "unknown")

            # Single retrieval call — fetch k_max docs
            returned_ids = search_fn(query, k=k_max)

            # hit@k_small  (top-5)
            h_small = 1.0 if gold_doc_id in returned_ids[:k_small] else 0.0

            # hit@k_max  (top-10)
            h_large = 1.0 if gold_doc_id in returned_ids[:k_max] else 0.0

            # MRR — 1-indexed rank within top-k_max
            if gold_doc_id in returned_ids[:k_max]:
                rank = returned_ids[:k_max].index(gold_doc_id) + 1
                mrr_val = 1.0 / rank
            else:
                mrr_val = 0.0

            hits_small.append(h_small)
            hits_large.append(h_large)
            mrr_scores.append(mrr_val)

            # Per-type accumulation
            if query_type not in by_type:
                by_type[query_type] = {
                    "hits_small": [],
                    "hits_large": [],
                    "mrr":        [],
                }
            by_type[query_type]["hits_small"].append(h_small)
            by_type[query_type]["hits_large"].append(h_large)
            by_type[query_type]["mrr"].append(mrr_val)

    def _mean(lst: list[float]) -> float:
        return sum(lst) / len(lst) if lst else 0.0

    # Build by_type output
    by_type_out: dict[str, dict[str, float]] = {}
    for qtype, acc in by_type.items():
        by_type_out[qtype] = {
            "recall@5":  _mean(acc["hits_small"]),
            "recall@10": _mean(acc["hits_large"]),
            "mrr":       _mean(acc["mrr"]),
        }

    return {
        "recall@5":  _mean(hits_small),
        "recall@10": _mean(hits_large),
        "mrr":       _mean(mrr_scores),
        "by_type":   by_type_out,
    }