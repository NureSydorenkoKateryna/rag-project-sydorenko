import argparse
import json
import time
from pathlib import Path

from src.retrieval.search import Retriever, make_retriever
from src.settings import CHROMA_DIR, DEFAULT_COLLECTION, EVAL_SET_PATH


def load_eval_set(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _rank(values: list[str], target: str) -> int | None:
    return values.index(target) + 1 if target in values else None


def evaluate(retriever: Retriever, eval_set: list[dict], k: int) -> dict:
    per_query = []
    for item in eval_set:
        hits = retriever.search(item["query"], k)
        chunk_rank = _rank([h.chunk_id for h in hits], item["chunk_id"])
        doc_rank = _rank([h.doc_id for h in hits], item["doc_id"])
        per_query.append({
            "id": item["id"],
            "query": item["query"],
            "expected_chunk_id": item["chunk_id"],
            "expected_doc_id": item["doc_id"],
            "chunk_found": chunk_rank is not None,
            "chunk_rank": chunk_rank,
            "doc_found": doc_rank is not None,
            "doc_rank": doc_rank,
            "top1_chunk_id": hits[0].chunk_id if hits else None,
            "top1_distance": round(hits[0].distance, 4) if hits else None,
        })
    n = len(per_query)
    return {
        "k": k,
        "queries": n,
        "recall_chunk": round(sum(q["chunk_found"] for q in per_query) / n, 4),
        "recall_doc": round(sum(q["doc_found"] for q in per_query) / n, 4),
        "found_chunk": sum(q["chunk_found"] for q in per_query),
        "found_doc": sum(q["doc_found"] for q in per_query),
        "per_query": per_query,
    }


def print_report(result: dict, collection: str) -> None:
    k = result["k"]
    print(f"Колекція: {collection}, k = {k}, запитів: {result['queries']}")
    print(f"{'id':<4} {'чанк':<6} {'ранг':>4}  {'книжка':<6} {'ранг':>4}  запит")
    for q in result["per_query"]:
        print(f"{q['id']:<4} {'так' if q['chunk_found'] else 'ні':<6} {q['chunk_rank'] or '-':>4}  "
              f"{'так' if q['doc_found'] else 'ні':<6} {q['doc_rank'] or '-':>4}  {q['query'][:70]}")
    print(f"Recall@{k} (чанк):  {result['recall_chunk']:.4f} ({result['found_chunk']}/{result['queries']})")
    print(f"Recall@{k} (книжка): {result['recall_doc']:.4f} ({result['found_doc']}/{result['queries']})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Обчислення Recall@k на оцінювальному наборі")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--eval-set", type=Path, default=EVAL_SET_PATH)
    ap.add_argument("--persist-dir", type=Path, default=CHROMA_DIR)
    ap.add_argument("--out", type=Path, help="зберегти результат у JSON")
    a = ap.parse_args()
    retriever = make_retriever(a.collection, a.persist_dir)
    started = time.perf_counter()
    res = evaluate(retriever, load_eval_set(a.eval_set), a.k)
    res = {"collection": a.collection, "hnsw": retriever.store.hnsw_config,
           "seconds": round(time.perf_counter() - started, 2), **res}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(res, a.collection)
