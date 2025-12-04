"""Search interface for Obsidian RAG."""

from dataclasses import dataclass

import chromadb

from .config import Config
from .embedder import Embedder


@dataclass
class SearchResult:
    """A single search result."""

    path: str  # Relative path to note
    folder: str  # Top-level folder
    chunk_index: int
    content: str  # The matching chunk content
    score: float  # Similarity score (0-1, higher is better)
    start_char: int
    end_char: int
    tags: list[str]  # Tags from this note


class Searcher:
    """Handles semantic search over the indexed vault."""

    def __init__(self, config: Config):
        """
        Initialize the searcher.

        Args:
            config: Application configuration
        """
        self.config = config
        self.chroma_client = chromadb.PersistentClient(path=str(config.chroma_path))
        self.collection = self.chroma_client.get_collection("obsidian_notes")
        self.embedder = Embedder(config.embedding.model, config.embedding.device)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        dedupe_by_file: bool = False,
        tags: list[str] | None = None,
        folder: str | None = None,
    ) -> list[SearchResult]:
        """
        Search for notes relevant to the query.

        Args:
            query: Natural language search query
            top_k: Number of results to return (default from config)
            dedupe_by_file: If True, return only the best chunk per file
            tags: Filter to notes containing ANY of these tags
            folder: Filter to notes in this folder (e.g., "1 Projects")

        Returns:
            List of SearchResult, sorted by relevance (best first)
        """
        top_k = top_k or self.config.search.default_top_k

        # Embed the query
        query_embedding = self.embedder.embed_single(query)

        # Build Chroma where clause for folder filtering (tags filtered post-query)
        where_clause = self._build_where_clause(folder=folder)

        # Fetch extra results if filtering by tags or deduping
        multiplier = 3 if dedupe_by_file else 1
        if tags:
            multiplier *= 5  # Fetch more when filtering by tags post-query
        n_results = top_k * multiplier

        # Query Chroma
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
            where=where_clause if where_clause else None,
        )

        # Convert to SearchResult objects
        # Chroma returns distances (lower is better for cosine)
        # Convert to similarity scores (higher is better): score = 1 - distance
        search_results: list[SearchResult] = []

        if not results["documents"] or not results["documents"][0]:
            return []

        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            distance = results["distances"][0][i]

            result_tags = meta["tags"].split(",") if meta.get("tags") else []

            search_results.append(
                SearchResult(
                    path=meta["path"],
                    folder=meta.get("folder", ""),
                    chunk_index=meta["chunk_index"],
                    content=doc,
                    score=1 - distance,  # Convert distance to similarity
                    start_char=meta["start_char"],
                    end_char=meta["end_char"],
                    tags=result_tags,
                )
            )

        # Filter by tags (post-query filtering since Chroma doesn't support $contains)
        if tags:
            tags_set = set(tags)
            search_results = [
                r for r in search_results if tags_set & set(r.tags)
            ]

        # Optionally dedupe
        if dedupe_by_file:
            # Keep only the highest-scoring chunk per unique path
            seen_paths: dict[str, SearchResult] = {}
            for result in search_results:
                if (
                    result.path not in seen_paths
                    or result.score > seen_paths[result.path].score
                ):
                    seen_paths[result.path] = result
            search_results = sorted(
                seen_paths.values(), key=lambda r: r.score, reverse=True
            )

        return search_results[:top_k]

    def _build_where_clause(
        self,
        folder: str | None = None,
    ) -> dict | None:
        """Build Chroma where clause for filtering."""
        if folder:
            return {"folder": {"$eq": folder}}
        return None
