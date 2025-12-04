"""Text chunking for Obsidian notes."""

import re
from dataclasses import dataclass

from .config import ChunkingConfig


@dataclass
class Chunk:
    """A chunk of text from a note."""

    index: int
    content: str
    start_char: int
    end_char: int


def count_words(text: str) -> int:
    """Count words in text."""
    return len(text.split())


def split_into_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs (double newline separated)."""
    # Split on double newlines, preserving code blocks
    paragraphs = re.split(r"\n\n+", text)
    return [p.strip() for p in paragraphs if p.strip()]


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    # Simple sentence splitting on period, question mark, exclamation
    # followed by space or end of string
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(content: str, config: ChunkingConfig) -> list[Chunk]:
    """
    Split content into overlapping chunks based on configuration.

    Args:
        content: The text content to chunk
        config: Chunking configuration with target_size, overlap, min_size

    Returns:
        List of Chunk objects with content and position information
    """
    if not content or not content.strip():
        return []

    word_count = count_words(content)

    # If content is smaller than min_size, return as single chunk
    if word_count <= config.min_size:
        return [
            Chunk(
                index=0,
                content=content.strip(),
                start_char=0,
                end_char=len(content),
            )
        ]

    # Split into paragraphs first
    paragraphs = split_into_paragraphs(content)

    chunks: list[Chunk] = []
    current_chunk_parts: list[str] = []
    current_word_count = 0
    chunk_start_char = 0
    current_char_pos = 0

    def finalize_chunk():
        """Create a chunk from current parts."""
        nonlocal current_chunk_parts, current_word_count, chunk_start_char

        if not current_chunk_parts:
            return

        chunk_content = "\n\n".join(current_chunk_parts)
        chunk_end_char = chunk_start_char + len(chunk_content)

        chunks.append(
            Chunk(
                index=len(chunks),
                content=chunk_content,
                start_char=chunk_start_char,
                end_char=chunk_end_char,
            )
        )

    for para in paragraphs:
        para_words = count_words(para)

        # If a single paragraph is larger than target, split it by sentences
        if para_words > config.target_size:
            # Finalize current chunk first if it has content
            if current_chunk_parts:
                finalize_chunk()
                # Handle overlap: keep some content for next chunk
                overlap_parts = _get_overlap_parts(
                    current_chunk_parts, config.overlap
                )
                current_chunk_parts = overlap_parts
                current_word_count = sum(count_words(p) for p in overlap_parts)
                chunk_start_char = current_char_pos

            # Split paragraph into sentences and chunk them
            sentences = split_into_sentences(para)
            for sentence in sentences:
                sentence_words = count_words(sentence)

                if current_word_count + sentence_words > config.target_size:
                    if current_chunk_parts:
                        finalize_chunk()
                        overlap_parts = _get_overlap_parts(
                            current_chunk_parts, config.overlap
                        )
                        current_chunk_parts = overlap_parts
                        current_word_count = sum(count_words(p) for p in overlap_parts)
                        chunk_start_char = current_char_pos

                current_chunk_parts.append(sentence)
                current_word_count += sentence_words

            current_char_pos += len(para) + 2  # +2 for paragraph separator
            continue

        # Check if adding this paragraph exceeds target
        if current_word_count + para_words > config.target_size:
            if current_chunk_parts:
                finalize_chunk()
                # Handle overlap
                overlap_parts = _get_overlap_parts(current_chunk_parts, config.overlap)
                current_chunk_parts = overlap_parts
                current_word_count = sum(count_words(p) for p in overlap_parts)
                chunk_start_char = current_char_pos

        current_chunk_parts.append(para)
        current_word_count += para_words
        current_char_pos += len(para) + 2  # +2 for paragraph separator

    # Finalize any remaining content
    if current_chunk_parts:
        finalize_chunk()

    # Filter out chunks that are too small (unless it's the only chunk)
    if len(chunks) > 1:
        chunks = [c for c in chunks if count_words(c.content) >= config.min_size]
        # Re-index after filtering
        for i, chunk in enumerate(chunks):
            chunk.index = i

    return chunks


def _get_overlap_parts(parts: list[str], overlap_words: int) -> list[str]:
    """Get parts from the end that total approximately overlap_words."""
    if not parts:
        return []

    overlap_parts: list[str] = []
    word_count = 0

    for part in reversed(parts):
        part_words = count_words(part)
        if word_count + part_words <= overlap_words:
            overlap_parts.insert(0, part)
            word_count += part_words
        else:
            break

    return overlap_parts
