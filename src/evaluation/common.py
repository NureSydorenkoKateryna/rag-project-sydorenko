import json
from pathlib import Path
from typing import Any

from src.generation.answer import answer, quiet_model_loading
from src.retrieval.hybrid import HybridRetriever
from src.settings import GENERATION_TOP_K, GUARD_ENABLED


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_system(query: str, retriever: HybridRetriever, k: int = GENERATION_TOP_K,
               guard: bool = GUARD_ENABLED) -> dict[str, Any]:
    # один прогін повної системи: гібридний пошук, генерація, перевірка контракту
    res = answer(query, retriever, k, guard)
    return {
        "query": query,
        "status": res.status,
        "attempts": res.attempts,
        "errors": res.errors,
        # книжки, передані моделі, у порядку RRF
        "source_doc_ids": [s.chunks[0].doc_id for s in res.sources],
        "source_titles": [s.chunks[0].metadata.get("title", "") for s in res.sources],
        "source_chunk_ids": [c.chunk_id for s in res.sources for c in s.chunks],
        # книжки, обрані моделлю, у порядку відповіді
        "chosen_doc_ids": [b.source.chunks[0].doc_id for b in res.books],
        "chosen_titles": [b.source.chunks[0].metadata.get("title", "") for b in res.books],
        "cited_chunk_ids": res.cited_chunk_ids,
        "text": res.text,
        "raw": res.raw,
    }


def setup() -> None:
    quiet_model_loading()
