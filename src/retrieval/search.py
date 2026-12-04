import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.embeddings.base import Embedder
from src.embeddings.sentence_transformer import SentenceTransformerEmbedder
from src.settings import CHROMA_DIR, DEFAULT_COLLECTION
from src.vectorstore.base import SearchHit, VectorStore
from src.vectorstore.chroma_store import ChromaVectorStore


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore):
        self.embedder = embedder
        self.store = store

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        hits = self.store.search(self.embedder.embed_query(query), k)
        return sorted(hits, key=lambda h: h.distance)


def make_retriever(collection: str = DEFAULT_COLLECTION, persist_dir: Path = CHROMA_DIR) -> Retriever:
    return Retriever(SentenceTransformerEmbedder(), ChromaVectorStore(collection, persist_dir))


def print_hits(query: str, hits: list[SearchHit]) -> None:
    print(f"Запит: {query}")
    print(f"{'#':>2}  {'distance':>8}  {'chunk_id':<24}  {'doc_id':<22}  title")
    for i, h in enumerate(hits, 1):
        print(f"{i:>2}  {h.distance:8.4f}  {h.chunk_id:<24}  {h.doc_id:<22}  {h.metadata.get('title', '')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Пошук найближчих чанків за текстовим запитом")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--persist-dir", type=Path, default=CHROMA_DIR)
    ap.add_argument("--json", action="store_true", help="вивести результат у форматі JSON")
    a = ap.parse_args()
    found = make_retriever(a.collection, a.persist_dir).search(a.query, a.k)
    if a.json:
        print(json.dumps([{k: v for k, v in asdict(h).items() if k != "text"} for h in found],
                         ensure_ascii=False, indent=2))
    else:
        print_hits(a.query, found)
