import argparse
import json
import logging
import time
from pathlib import Path

from src.embeddings.base import Embedder
from src.embeddings.sentence_transformer import SentenceTransformerEmbedder
from src.settings import CHROMA_DIR, CHUNKS_PATH, EXPERIMENTS_DIR
from src.vectorstore.base import ChunkRecord, VectorStore
from src.vectorstore.chroma_store import ChromaVectorStore

log = logging.getLogger("build_index")

META_FIELDS = ("doc_id", "chunk_index", "title", "author", "date", "genres")


def load_chunks(path: Path) -> list[ChunkRecord]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return [ChunkRecord(r["chunk_id"], r["text"], {k: r[k] for k in META_FIELDS}) for r in rows]


def index_chunks(records: list[ChunkRecord], embedder: Embedder, store: VectorStore, batch_size: int,
                 encode_batch: int) -> None:
    total = len(records)
    started = time.perf_counter()
    for start in range(0, total, batch_size):
        batch = records[start:start + batch_size]
        store.add(batch, embedder.embed_documents([r.text for r in batch], batch_size=encode_batch))
        done = start + len(batch)
        log.info("оброблено %d / %d (%.1f%%), %.0f с", done, total, done / total * 100,
                 time.perf_counter() - started)


def create_store(collection: str, config: dict, persist_dir: Path, recreate: bool,
                 embedding_model: str) -> ChromaVectorStore:
    if recreate and collection in ChromaVectorStore.list_collections(persist_dir):
        ChromaVectorStore.delete(collection, persist_dir)
        log.info("колекцію %s видалено перед повторним створенням", collection)
    return ChromaVectorStore(collection, persist_dir, hnsw=config.get("hnsw"), create=True,
                             embedding_model=embedding_model)


def write_stats(store: ChromaVectorStore, embedder: Embedder, config: dict, seconds: float) -> dict:
    stats = {
        "collection": store.name,
        "config_name": config.get("name", store.name),
        "embedding_model": embedder.model_name,
        "vectors": store.count(),
        "dimension": embedder.dimension,
        "hnsw": store.hnsw_config,
        "build_seconds": round(seconds, 1),
    }
    out = EXPERIMENTS_DIR / store.name / "index_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description="Побудова векторного індексу Chroma з чанків")
    ap.add_argument("--config", type=Path, help="JSON-конфігурація колекції (tests/collection-configs)")
    ap.add_argument("--collection", help="назва колекції; за замовчуванням з конфігурації")
    ap.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    ap.add_argument("--batch-size", type=int, default=512, help="кількість чанків в одному записі до сховища")
    ap.add_argument("--encode-batch", type=int, default=64)
    ap.add_argument("--recreate", action="store_true", help="видалити колекцію, якщо вона вже існує")
    ap.add_argument("--persist-dir", type=Path, default=CHROMA_DIR)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8")) if a.config else {}
    name = a.collection or cfg.get("collection")
    if not name:
        ap.error("потрібно вказати --collection або --config з полем collection")

    records = load_chunks(a.chunks)
    embedder = SentenceTransformerEmbedder()
    store = create_store(name, cfg, a.persist_dir, a.recreate, embedder.model_name)
    log.info("чанків: %d, модель: %s, колекція: %s, hnsw: %s", len(records), embedder.model_name, store.name,
             store.hnsw_config)
    started = time.perf_counter()
    index_chunks(records, embedder, store, a.batch_size, a.encode_batch)
    print(json.dumps(write_stats(store, embedder, cfg, time.perf_counter() - started), ensure_ascii=False, indent=2))
