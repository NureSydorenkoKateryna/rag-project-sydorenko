import argparse
import json
import time
from pathlib import Path

from src.embeddings.sentence_transformer import SentenceTransformerEmbedder
from src.evaluation.recall import evaluate, load_eval_set
from src.retrieval.search import Retriever
from src.settings import CHROMA_DIR, COLLECTION_CONFIGS_DIR, EVAL_SET_PATH, EXPERIMENTS_DIR
from src.vectorstore.chroma_store import ChromaVectorStore


def run(configs: list[Path], ks: list[int], eval_path: Path, persist_dir: Path, out_dir: Path,
        collection_override: str | None) -> dict:
    embedder = SentenceTransformerEmbedder()
    eval_set = load_eval_set(eval_path)
    summary = []
    for cfg_path in configs:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        collection = collection_override or cfg["collection"]
        store = ChromaVectorStore(collection, persist_dir)
        retriever = Retriever(embedder, store)
        row = {"config": cfg.get("name", cfg_path.stem), "collection": collection, "hnsw": store.hnsw_config}
        for k in ks:
            started = time.perf_counter()
            res = evaluate(retriever, eval_set, k)
            res = {"config": row["config"], "collection": collection, "hnsw": row["hnsw"],
                   "seconds": round(time.perf_counter() - started, 2), **res}
            target = out_dir / collection / f"recall@{k}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            row[f"recall_chunk@{k}"] = res["recall_chunk"]
            row[f"recall_doc@{k}"] = res["recall_doc"]
            row[f"seconds@{k}"] = res["seconds"]
        summary.append(row)
    queries = len(eval_set)

    best = {}
    for k in ks:
        key = lambda r: (r[f"recall_chunk@{k}"], r[f"recall_doc@{k}"])
        top = max(map(key, summary))
        best[k] = [r["config"] for r in summary if key(r) == top]
    result = {"eval_set": str(eval_path), "queries": queries, "ks": ks, "results": summary, "best": best}
    (out_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def print_summary(result: dict) -> None:
    ks = result["ks"]
    head = "".join(f"  R@{k} чанк  R@{k} книжка" for k in ks)
    print(f"{'конфігурація':<18}{head}")
    for r in result["results"]:
        cells = "".join(f"  {r[f'recall_chunk@{k}']:>9.4f}  {r[f'recall_doc@{k}']:>11.4f}" for k in ks)
        print(f"{r['config']:<18}{cells}")
    for k, names in result["best"].items():
        label = "Найкраща конфігурація" if len(names) == 1 else "Найкращі конфігурації (однаковий recall)"
        print(f"{label} для k = {k}: {', '.join(names)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Порівняння конфігурацій колекцій за Recall@k")
    ap.add_argument("--configs", type=Path, nargs="*", help="JSON-конфігурації; за замовчуванням усі з каталогу")
    ap.add_argument("--collection", help="провести експеримент над цією колекцією замість вказаної в конфігурації")
    ap.add_argument("-k", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--eval-set", type=Path, default=EVAL_SET_PATH)
    ap.add_argument("--persist-dir", type=Path, default=CHROMA_DIR)
    ap.add_argument("--out-dir", type=Path, default=EXPERIMENTS_DIR)
    a = ap.parse_args()
    paths = a.configs or sorted(COLLECTION_CONFIGS_DIR.glob("*.json"))
    print_summary(run(paths, a.k, a.eval_set.resolve(), a.persist_dir.resolve(), a.out_dir.resolve(), a.collection))
