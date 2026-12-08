import argparse
from dataclasses import dataclass
from typing import Any, Sequence

from src.retrieval.bm25 import BM25Retriever, make_bm25_retriever
from src.retrieval.dense import Retriever, make_retriever
from src.settings import DEFAULT_COLLECTION, HYBRID_CANDIDATES, HYBRID_MODE, RRF_K



@dataclass
class HybridHit:
    chunk_id: str
    doc_id: str
    score: float
    dense_rank: int | None
    bm25_rank: int | None
    text: str
    metadata: dict[str, Any]


def rrf(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ids in rankings:
        for rank, chunk_id in enumerate(ids, 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    def __init__(self, dense: Retriever, sparse: BM25Retriever, rrf_k: int = RRF_K, candidates: int = HYBRID_CANDIDATES,
                 mode: str = HYBRID_MODE):
        if mode not in ("chunk", "book"):
            raise ValueError(f"невідомий режим гібридного пошуку: {mode}")
        self.mode = mode
        self.dense = dense
        self.sparse = sparse
        self.rrf_k = rrf_k
        self.candidates = candidates

    def search(self, query: str, k: int = 5) -> list[HybridHit]:
        n = max(k, self.candidates)
        dense = self.dense.search(query, n)
        sparse = self.sparse.search(query, n)
        if self.mode == "book":
            return self._merge_books(dense, sparse, k)
        return self._merge_chunks(dense, sparse, k)

    def _merge_books(self, dense: list, sparse: list, k: int) -> list[HybridHit]:
        # списки вже відсортовані, тому перший чанк книжки є її найкращим результатом
        best = []
        for hits in (dense, sparse):
            books: dict[str, Any] = {}
            for h in hits:
                books.setdefault(h.doc_id, h)
            best.append(books)
        dense_ranks, bm25_ranks = ({d: i for i, d in enumerate(books, 1)} for books in best)
        scores = rrf([list(dense_ranks), list(bm25_ranks)], self.rrf_k)
        result = []
        for doc_id in sorted(scores, key=lambda d: (-scores[d], d))[:k]:
            chunks = {h.chunk_id: h for h in (books.get(doc_id) for books in best) if h}
            result += [HybridHit(c, doc_id, scores[doc_id], dense_ranks.get(doc_id), bm25_ranks.get(doc_id),
                                 h.text, h.metadata) for c, h in chunks.items()]
        return result

    def _merge_chunks(self, dense: list, sparse: list, k: int) -> list[HybridHit]:
        dense_ranks = {h.chunk_id: i for i, h in enumerate(dense, 1)}
        bm25_ranks = {h.chunk_id: i for i, h in enumerate(sparse, 1)}
        hits = {h.chunk_id: h for h in [*dense, *sparse]}
        scores = rrf([list(dense_ranks), list(bm25_ranks)], self.rrf_k)
        # за однакової оцінки порядок визначає chunk_id, щоб результат був відтворюваним
        top = sorted(scores, key=lambda c: (-scores[c], c))[:k]
        return [HybridHit(c, hits[c].doc_id, scores[c], dense_ranks.get(c), bm25_ranks.get(c),
                          hits[c].text, hits[c].metadata) for c in top]


def make_hybrid_retriever(collection: str = DEFAULT_COLLECTION,
                          candidates: int = HYBRID_CANDIDATES,
                          mode: str = HYBRID_MODE) -> HybridRetriever:
    return HybridRetriever(make_retriever(collection), make_bm25_retriever(), candidates=candidates, mode=mode)


def print_hits(query: str, hits: list[HybridHit]) -> None:
    print(f"Запит: {query}")
    print(f"{'#':>2}  {'rrf':>7}  {'dense':>5}  {'bm25':>5}  {'chunk_id':<24}  {'doc_id':<22}  title")
    for i, h in enumerate(hits, 1):
        print(f"{i:>2}  {h.score:7.5f}  {h.dense_rank or '-':>5}  {h.bm25_rank or '-':>5}  "
              f"{h.chunk_id:<24}  {h.doc_id:<22}  {h.metadata.get('title', '')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Гібридний пошук (щільний + BM25) через RRF")
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--candidates", type=int, default=HYBRID_CANDIDATES)
    ap.add_argument("--mode", choices=("book", "chunk"), default=HYBRID_MODE)
    a = ap.parse_args()
    print_hits(a.query, make_hybrid_retriever(a.collection, a.candidates, a.mode).search(a.query, a.k))
