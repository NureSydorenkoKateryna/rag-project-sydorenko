from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    chunk_id: str
    doc_id: str
    score: float
    distance: float
    text: str
    metadata: dict[str, Any]


@runtime_checkable
class VectorStore(Protocol):
    def add(self, records: Sequence[ChunkRecord], embeddings: np.ndarray) -> None: ...

    def count(self) -> int: ...

    def search(self, query_embedding: np.ndarray, k: int) -> list[SearchHit]: ...
