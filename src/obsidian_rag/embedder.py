"""Embedding model wrapper for Obsidian RAG."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def _get_model(model_name: str, device: str) -> SentenceTransformer:
    """Load and cache the sentence transformer model."""
    return SentenceTransformer(model_name, device=device)


class Embedder:
    """Wrapper for generating text embeddings."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5", device: str = "mps"):
        """
        Initialize the embedder.

        Args:
            model_name: HuggingFace model name for sentence-transformers
            device: Device to run model on ("cpu", "mps", "cuda")
        """
        self.model_name = model_name
        self.device = device
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the model on first use."""
        if self._model is None:
            self._model = _get_model(self.model_name, self.device)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors (each a list of floats)
        """
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_single(self, text: str) -> list[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text string to embed

        Returns:
            Embedding vector as list of floats
        """
        embeddings = self.embed([text])
        return embeddings[0] if embeddings else []
