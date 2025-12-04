"""Vault indexing for Obsidian RAG."""

import fnmatch
import hashlib
import logging
from pathlib import Path
from typing import TypedDict

import chromadb

from .chunker import chunk_text
from .config import Config
from .embedder import Embedder
from .metadata import extract_metadata

logger = logging.getLogger(__name__)


class IndexStats(TypedDict):
    """Statistics from an indexing operation."""

    added: int
    updated: int
    deleted: int
    unchanged: int
    errors: int


class Indexer:
    """Handles vault scanning and indexing into ChromaDB."""

    def __init__(self, config: Config):
        """
        Initialize the indexer.

        Args:
            config: Application configuration
        """
        self.config = config

        # Ensure chroma directory exists
        config.chroma_path.mkdir(parents=True, exist_ok=True)

        self.chroma_client = chromadb.PersistentClient(path=str(config.chroma_path))
        self.collection = self.chroma_client.get_or_create_collection(
            name="obsidian_notes",
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = Embedder(config.embedding.model, config.embedding.device)

    def sync(self) -> IndexStats:
        """
        Synchronize the index with the current vault state.

        Returns:
            Statistics about what was added, updated, deleted, unchanged
        """
        stats: IndexStats = {
            "added": 0,
            "updated": 0,
            "deleted": 0,
            "unchanged": 0,
            "errors": 0,
        }

        # Get current indexed files and their hashes
        indexed_files = self._get_indexed_files()

        # Scan vault for markdown files
        vault_files = self._scan_vault()

        seen_paths: set[str] = set()

        for file_path in vault_files:
            relative_path = str(file_path.relative_to(self.config.vault_path))
            seen_paths.add(relative_path)

            try:
                content = self._read_file(file_path)
                if content is None:
                    stats["errors"] += 1
                    continue

                content_hash = self._hash_content(content)

                if relative_path not in indexed_files:
                    # New file
                    self._index_file(file_path, relative_path, content_hash, content)
                    stats["added"] += 1
                elif indexed_files[relative_path] != content_hash:
                    # Updated file
                    self._delete_file(relative_path)
                    self._index_file(file_path, relative_path, content_hash, content)
                    stats["updated"] += 1
                else:
                    # Unchanged
                    stats["unchanged"] += 1

            except Exception as e:
                logger.warning(f"Error indexing {relative_path}: {e}")
                stats["errors"] += 1

        # Delete files that no longer exist
        for relative_path in indexed_files:
            if relative_path not in seen_paths:
                self._delete_file(relative_path)
                stats["deleted"] += 1

        return stats

    def _scan_vault(self) -> list[Path]:
        """Scan vault for markdown files, respecting exclude patterns."""
        vault_path = self.config.vault_path
        exclude_patterns = self.config.indexing.exclude_patterns

        files: list[Path] = []

        for md_file in vault_path.rglob("*.md"):
            relative = str(md_file.relative_to(vault_path))

            # Check against exclude patterns
            excluded = False
            for pattern in exclude_patterns:
                if fnmatch.fnmatch(relative, pattern):
                    excluded = True
                    break

            if not excluded:
                files.append(md_file)

        return files

    def _read_file(self, file_path: Path) -> str | None:
        """
        Read file content, handling encoding issues and iCloud stubs.

        Returns None if file cannot be read.
        """
        encodings = ["utf-8", "utf-8-sig", "latin-1"]

        for encoding in encodings:
            try:
                content = file_path.read_text(encoding=encoding)
                # Check for empty content (might be iCloud stub)
                if not content.strip():
                    logger.debug(f"Empty file (possibly iCloud stub): {file_path}")
                    return None
                return content
            except UnicodeDecodeError:
                continue
            except FileNotFoundError:
                logger.warning(f"File not found (possibly iCloud stub): {file_path}")
                return None
            except Exception as e:
                logger.warning(f"Error reading {file_path}: {e}")
                return None

        logger.warning(f"Could not decode file with any encoding: {file_path}")
        return None

    def _hash_content(self, content: str) -> str:
        """Generate MD5 hash of content."""
        return hashlib.md5(content.encode("utf-8")).hexdigest()

    def _get_indexed_files(self) -> dict[str, str]:
        """
        Get mapping of indexed file paths to their content hashes.

        Returns:
            Dict mapping relative_path -> content_hash
        """
        try:
            # Get all documents with metadata
            result = self.collection.get(include=["metadatas"])

            file_hashes: dict[str, str] = {}
            for metadata in result["metadatas"]:
                path = metadata["path"]
                content_hash = metadata["content_hash"]
                # Only need one chunk per file to get the hash
                if path not in file_hashes:
                    file_hashes[path] = content_hash

            return file_hashes
        except Exception:
            return {}

    def _index_file(
        self,
        file_path: Path,
        relative_path: str,
        content_hash: str,
        content: str,
    ) -> None:
        """Index a single file: extract metadata, chunk, embed, store."""
        # Extract metadata and normalize content
        metadata, normalized_content = extract_metadata(content)

        # Chunk the normalized content (frontmatter stripped, wikilinks normalized)
        chunks = chunk_text(normalized_content, self.config.chunking)

        if not chunks:
            return

        # Determine folder (first path component, empty for root-level files)
        path_parts = Path(relative_path).parts
        # If there's only one part, file is at root level
        folder = path_parts[0] if len(path_parts) > 1 else ""

        # Generate IDs: "{relative_path}::chunk::{index}"
        ids = [f"{relative_path}::chunk::{chunk.index}" for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        embeddings = self.embedder.embed(documents)
        metadatas = [
            {
                "path": relative_path,
                "folder": folder,
                "chunk_index": chunk.index,
                "content_hash": content_hash,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "tags": ",".join(metadata.tags),  # Comma-separated for Chroma filtering
            }
            for chunk in chunks
        ]

        # Upsert to Chroma
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def _delete_file(self, relative_path: str) -> None:
        """Remove all chunks for a file from the index."""
        try:
            # Query for all chunks with this path
            result = self.collection.get(
                where={"path": {"$eq": relative_path}},
                include=["metadatas"],
            )

            if result["ids"]:
                self.collection.delete(ids=result["ids"])
        except Exception as e:
            logger.warning(f"Error deleting {relative_path} from index: {e}")
