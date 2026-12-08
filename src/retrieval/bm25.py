import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from src.indexing.build_index import load_chunks
from src.settings import CHUNKS_PATH
from src.vectorstore.base import ChunkRecord


@dataclass
class BM25Hit:
    chunk_id: str
    doc_id: str
    score: float
    text: str
    metadata: dict[str, Any]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    def __init__(self, records: Sequence[ChunkRecord]):
        self.records = list(records)
        self.index = BM25Okapi([tokenize(r.text) for r in self.records])

    def search(self, query: str, k: int = 5) -> list[BM25Hit]:
        scores = self.index.get_scores(tokenize(query))
        top = np.argsort(-scores, kind="stable")[:k]
        # чанки з нульовою оцінкою не містять жодного слова запиту
        return [BM25Hit(r.chunk_id, r.metadata.get("doc_id", ""), float(scores[i]), r.text, r.metadata)
                for i in top if scores[i] > 0 for r in (self.records[i],)]


def make_bm25_retriever(chunks_path: Path = CHUNKS_PATH) -> BM25Retriever:
    return BM25Retriever(load_chunks(chunks_path))


def print_hits(query: str, hits: list[BM25Hit]) -> None:
    print(f"Запит: {query}")
    print(f"{'#':>2}  {'score':>8}  {'chunk_id':<24}  {'doc_id':<22}  title")
    for i, h in enumerate(hits, 1):
        print(f"{i:>2}  {h.score:8.4f}  {h.chunk_id:<24}  {h.doc_id:<22}  {h.metadata.get('title', '')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Розріджений пошук BM25 за текстовим запитом")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    a = ap.parse_args()
    print_hits(a.query, make_bm25_retriever(a.chunks).search(a.query, a.k))
