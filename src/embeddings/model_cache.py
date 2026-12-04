from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from src.settings import MODEL_CACHE_DIR


# для sentence-transformers на CPU достатньо ваг safetensors, інші формати не завантажуються
IGNORE_PATTERNS = ["onnx/*", "openvino/*", "*.onnx", "pytorch_model.bin"]


def model_file(model_name: str, filename: str, cache_dir: Path = MODEL_CACHE_DIR) -> Path:
    return Path(hf_hub_download(model_name, filename, cache_dir=str(cache_dir)))


def model_dir(model_name: str, cache_dir: Path = MODEL_CACHE_DIR) -> Path:
    return Path(snapshot_download(model_name, cache_dir=str(cache_dir), ignore_patterns=IGNORE_PATTERNS))
