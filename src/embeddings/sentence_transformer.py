from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from src.embeddings.model_cache import model_dir
from src.settings import MODEL_NAME


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu"):
        self.model_name = model_name
        self._model = SentenceTransformer(str(model_dir(model_name)), device=device)

    @property
    def dimension(self) -> int:
        return self._model.get_embedding_dimension()

    def embed_documents(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        return self._model.encode(list(texts), batch_size=batch_size,
                                  convert_to_numpy=True, show_progress_bar=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self._model.encode(text, convert_to_numpy=True)
