"""Metadata extraction for Obsidian notes."""

import re
from dataclasses import dataclass

import yaml


@dataclass
class NoteMetadata:
    """Extracted metadata from an Obsidian note."""

    tags: list[str]
    aliases: list[str]
    title: str | None
    frontmatter: dict  # Raw frontmatter for future use


def extract_frontmatter(content: str) -> tuple[dict, str]:
    """
    Extract YAML frontmatter and return (metadata_dict, body_without_frontmatter).

    Returns empty dict if no valid frontmatter found.
    """
    match = re.match(r"^---\n(.*?)\n---\n?", content, re.DOTALL)
    if match:
        try:
            metadata = yaml.safe_load(match.group(1)) or {}
            body = content[match.end() :]
            return metadata, body
        except yaml.YAMLError:
            pass
    return {}, content


def extract_tags(content: str, frontmatter: dict) -> list[str]:
    """
    Extract tags from both frontmatter and inline #hashtags.

    Handles:
    - frontmatter tags: field (as list or string)
    - Inline #tags anywhere in content
    - Deduplicates and sorts alphabetically
    """
    tags = set()

    # From frontmatter 'tags' field
    if "tags" in frontmatter:
        fm_tags = frontmatter["tags"]
        if isinstance(fm_tags, list):
            tags.update(str(t) for t in fm_tags)
        elif isinstance(fm_tags, str):
            # Handle comma-separated or single tag
            tags.update(t.strip() for t in fm_tags.split(","))

    # Inline hashtags (e.g., #code-leverage, #project)
    # Match # followed by letter, then alphanumeric/underscore/hyphen
    inline_tags = re.findall(r"#([a-zA-Z][a-zA-Z0-9_-]*)", content)
    tags.update(inline_tags)

    # Remove empty strings and sort
    return sorted(t for t in tags if t)


def normalize_wikilinks(content: str) -> str:
    """
    Convert [[wikilinks]] to plain text for better embedding.

    Examples:
    - [[Note Title]] -> Note Title
    - [[Note Title|Display Text]] -> Display Text
    """
    # Handle aliased links: [[target|display]] -> display
    content = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", content)
    # Handle simple links: [[target]] -> target
    content = re.sub(r"\[\[([^\]]+)\]\]", r"\1", content)
    return content


def extract_metadata(content: str) -> tuple[NoteMetadata, str]:
    """
    Extract all metadata from a note and return cleaned body.

    Returns:
        (NoteMetadata, body_with_normalized_links)
    """
    frontmatter, body = extract_frontmatter(content)
    tags = extract_tags(content, frontmatter)

    # Extract aliases from frontmatter
    aliases = []
    if "aliases" in frontmatter:
        fm_aliases = frontmatter["aliases"]
        if isinstance(fm_aliases, list):
            aliases = [str(a) for a in fm_aliases]
        elif isinstance(fm_aliases, str):
            aliases = [fm_aliases]

    # Normalize wikilinks in body for embedding
    normalized_body = normalize_wikilinks(body)

    return (
        NoteMetadata(
            tags=tags,
            aliases=aliases,
            title=frontmatter.get("title"),
            frontmatter=frontmatter,
        ),
        normalized_body,
    )
