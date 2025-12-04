"""Configuration loading for Obsidian RAG."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class EmbeddingConfig:
    """Configuration for the embedding model."""

    model: str = "BAAI/bge-base-en-v1.5"
    device: str = "mps"


@dataclass
class ChunkingConfig:
    """Configuration for text chunking."""

    target_size: int = 400  # words
    overlap: int = 50  # words
    min_size: int = 100  # words


@dataclass
class IndexingConfig:
    """Configuration for vault indexing."""

    exclude_patterns: list[str] = field(
        default_factory=lambda: [
            ".obsidian/**",
            ".trash/**",
            ".*/**",
        ]
    )


@dataclass
class SearchConfig:
    """Configuration for search behavior."""

    default_top_k: int = 5
    include_content: bool = True


@dataclass
class Config:
    """Main configuration container."""

    vault_path: Path
    chroma_path: Path
    embedding: EmbeddingConfig
    chunking: ChunkingConfig
    indexing: IndexingConfig
    search: SearchConfig


def load_config(config_path: Path | None = None) -> Config:
    """
    Load configuration from YAML file.

    Default config location: ~/.obsidian-rag/config.yaml
    """
    if config_path is None:
        config_path = Path.home() / ".obsidian-rag" / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            f"Create one with your vault_path setting."
        )

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    # Expand ~ in paths
    vault_path = Path(raw["vault_path"]).expanduser()
    chroma_path = Path(raw.get("chroma_path", "~/.obsidian-rag/chroma")).expanduser()

    # Parse nested configs with defaults
    embedding_raw = raw.get("embedding", {})
    embedding = EmbeddingConfig(
        model=embedding_raw.get("model", EmbeddingConfig.model),
        device=embedding_raw.get("device", EmbeddingConfig.device),
    )

    chunking_raw = raw.get("chunking", {})
    chunking = ChunkingConfig(
        target_size=chunking_raw.get("target_size", ChunkingConfig.target_size),
        overlap=chunking_raw.get("overlap", ChunkingConfig.overlap),
        min_size=chunking_raw.get("min_size", ChunkingConfig.min_size),
    )

    indexing_raw = raw.get("indexing", {})
    indexing = IndexingConfig(
        exclude_patterns=indexing_raw.get(
            "exclude_patterns", IndexingConfig().exclude_patterns
        ),
    )

    search_raw = raw.get("search", {})
    search = SearchConfig(
        default_top_k=search_raw.get("default_top_k", SearchConfig.default_top_k),
        include_content=search_raw.get("include_content", SearchConfig.include_content),
    )

    return Config(
        vault_path=vault_path,
        chroma_path=chroma_path,
        embedding=embedding,
        chunking=chunking,
        indexing=indexing,
        search=search,
    )
