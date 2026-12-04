from tokenizers import Tokenizer

from src.embeddings.model_cache import model_file
from src.settings import MODEL_NAME


class HFTokenizer:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._tk = Tokenizer.from_file(str(model_file(model_name, "tokenizer.json")))

    def encode(self, text: str) -> list[int]:
        return self._tk.encode(text, add_special_tokens=False).ids

    def count(self, text: str) -> int:
        return len(self.encode(text))
