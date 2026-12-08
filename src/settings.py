from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_MAX_TOKENS = 512
MODEL_CACHE_DIR = ROOT / "models"

CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
CHROMA_DIR = ROOT / "data" / "index" / "chroma"
DEFAULT_COLLECTION = "books_cosine_accurate"

EVAL_SET_PATH = ROOT / "tests" / "eval-set.jsonl"
COLLECTION_CONFIGS_DIR = ROOT / "tests" / "collection-configs"
EXPERIMENTS_DIR = ROOT / "tests" / "experiments"

RRF_K = 60
HYBRID_CANDIDATES = 50
