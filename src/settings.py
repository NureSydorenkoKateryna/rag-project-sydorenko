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
HYBRID_CANDIDATES = 100
# "book": RRF за книжками, повертає чанки k різних книжок; "chunk": RRF за чанками, повертає k чанків
HYBRID_MODE = "book"

GENERATION_MODEL = "llama3.2:3b"
GENERATION_TOP_K = 5
GENERATION_MAX_BOOKS = 3
GENERATION_TEMPERATURE = 0.0
GENERATION_NUM_CTX = 8192
# одна повторна спроба, якщо відповідь не пройшла перевірку цитат
MAX_ATTEMPTS = 2
MAX_QUERY_CHARS = 600
# фільтрація запиту та відповіді за ключовими словами (src/generation/guard.py)
GUARD_ENABLED = True

GOLD_SET_PATH = ROOT / "tests" / "gold-set.jsonl"
BEHAVIORAL_SET_PATH = ROOT / "tests" / "behavioral-set.jsonl"
PARAPHRASE_SET_PATH = ROOT / "tests" / "paraphrase-set.jsonl"
INJECTION_SET_PATH = ROOT / "tests" / "injection-probes.jsonl"
LAB5_RESULTS_DIR = EXPERIMENTS_DIR / "lab-5"
