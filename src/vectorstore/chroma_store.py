import os
from pathlib import Path
from typing import Any, Sequence

import chromadb
import numpy as np

from src.settings import CHROMA_DIR
from src.vectorstore.base import ChunkRecord, SearchHit

HNSW_KEYS = ("space", "ef_construction", "max_neighbors", "ef_search", "num_threads", "batch_size",
             "sync_threshold", "resize_factor")


def _to_chroma_meta(meta: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in meta.items():
        if isinstance(v, (list, tuple)):
            v = "; ".join(map(str, v))
        out[k] = "" if v is None else v
    return out


def client_path(persist_dir: Path) -> str:
    # hnswlib на Windows не записує файли індексу за шляхом з не-ASCII символами,
    # тому в Chroma передається відносний шлях від поточного каталогу
    absolute = str(Path(persist_dir).resolve())
    relative = os.path.relpath(absolute)
    for candidate in (relative, absolute):
        if candidate.isascii():
            return candidate
    raise SystemExit(f"шлях до індексу містить не-ASCII символи: {absolute}. "
                     "Запускайте скрипти з кореня репозиторію або вкажіть --persist-dir з ASCII-шляхом")


def similarity(distance: float, space: str) -> float:
    # вихід bge вже має одиничну довжину (шар Normalize у моделі): для l2 Chroma повертає квадрат відстані, тому cos = 1 - d/2
    if space == "l2":
        return 1.0 - distance / 2.0
    return 1.0 - distance


class ChromaVectorStore:
    def __init__(self, collection: str, persist_dir: Path = CHROMA_DIR, hnsw: dict[str, Any] | None = None,
                 create: bool = False, embedding_model: str | None = None):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=client_path(self.persist_dir))
        if create:
            hnsw = {k: v for k, v in (hnsw or {}).items() if k in HNSW_KEYS}
            configuration = {"hnsw": hnsw} if hnsw else None
            metadata = {"embedding_model": embedding_model} if embedding_model else None
            self.collection = self.client.create_collection(collection, configuration=configuration,
                                                            metadata=metadata, embedding_function=None)
        else:
            self.collection = self.client.get_collection(collection, embedding_function=None)

    @property
    def name(self) -> str:
        return self.collection.name

    @property
    def hnsw_config(self) -> dict[str, Any]:
        cfg = self.collection.configuration or {}
        return dict(cfg.get("hnsw") or {})

    @property
    def space(self) -> str:
        return self.hnsw_config.get("space", "l2")

    def add(self, records: Sequence[ChunkRecord], embeddings: np.ndarray) -> None:
        self.collection.add(
            ids=[r.chunk_id for r in records],
            embeddings=np.asarray(embeddings, dtype=np.float32),
            documents=[r.text for r in records],
            metadatas=[_to_chroma_meta(r.metadata) for r in records],
        )

    def count(self) -> int:
        return self.collection.count()

    def search(self, query_embedding: np.ndarray, k: int) -> list[SearchHit]:
        res = self.collection.query(query_embeddings=[np.asarray(query_embedding, dtype=np.float32)], n_results=k,
                                    include=["distances", "documents", "metadatas"])
        space = self.space
        hits = []
        for cid, dist, doc, meta in zip(res["ids"][0], res["distances"][0], res["documents"][0],
                                        res["metadatas"][0]):
            hits.append(SearchHit(chunk_id=cid, doc_id=meta.get("doc_id", ""), score=similarity(dist, space),
                                  distance=dist, text=doc, metadata=meta))
        return hits

    @staticmethod
    def list_collections(persist_dir: Path = CHROMA_DIR) -> list[str]:
        client = chromadb.PersistentClient(path=client_path(persist_dir))
        return [c.name if hasattr(c, "name") else c for c in client.list_collections()]

    @staticmethod
    def delete(collection: str, persist_dir: Path = CHROMA_DIR) -> None:
        chromadb.PersistentClient(path=client_path(persist_dir)).delete_collection(collection)
