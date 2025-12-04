"""Command-line interface for Obsidian RAG."""

import shutil
from pathlib import Path

import click

from .config import load_config
from .indexer import Indexer
from .search import Searcher


@click.group()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=False),
    default=None,
    help="Path to config file (default: ~/.obsidian-rag/config.yaml)",
)
@click.pass_context
def main(ctx: click.Context, config: str | None) -> None:
    """Obsidian RAG - Semantic search for your Obsidian vault."""
    ctx.ensure_object(dict)
    config_path = Path(config) if config else None
    ctx.obj["config"] = load_config(config_path)


@main.command()
@click.option("--rebuild", is_flag=True, help="Delete existing index and rebuild from scratch")
@click.pass_context
def index(ctx: click.Context, rebuild: bool) -> None:
    """Index or re-index the Obsidian vault."""
    config = ctx.obj["config"]

    if rebuild:
        click.echo("Rebuilding index from scratch...")
        chroma_path = Path(config.chroma_path)
        if chroma_path.exists():
            shutil.rmtree(chroma_path)
            click.echo(f"Deleted existing index at {chroma_path}")

    indexer = Indexer(config)

    click.echo(f"Indexing vault: {config.vault_path}")
    click.echo("This may take a few minutes on first run...")

    stats = indexer.sync()

    click.echo(
        f"Done: {stats['added']} added, {stats['updated']} updated, "
        f"{stats['deleted']} deleted, {stats['unchanged']} unchanged"
    )
    if stats["errors"]:
        click.echo(f"Errors: {stats['errors']} files could not be indexed")


@main.command()
@click.argument("query")
@click.option("--top-k", "-k", default=5, help="Number of results")
@click.option("--dedupe/--no-dedupe", default=False, help="Deduplicate by file")
@click.option("--tag", "-t", multiple=True, help="Filter by tag (can specify multiple)")
@click.option("--folder", "-f", help="Filter by folder (e.g., '1 Projects')")
@click.pass_context
def search(
    ctx: click.Context,
    query: str,
    top_k: int,
    dedupe: bool,
    tag: tuple[str, ...],
    folder: str | None,
) -> None:
    """Search the vault for relevant notes."""
    config = ctx.obj["config"]
    searcher = Searcher(config)

    results = searcher.search(
        query,
        top_k=top_k,
        dedupe_by_file=dedupe,
        tags=list(tag) if tag else None,
        folder=folder,
    )

    if not results:
        click.echo("No results found.")
        return

    for i, result in enumerate(results, 1):
        click.echo(f"\n--- Result {i} (score: {result.score:.3f}) ---")
        click.echo(f"File: {result.path}")
        click.echo(f"Folder: {result.folder}")
        click.echo(f"Tags: {', '.join(result.tags) if result.tags else '(none)'}")
        click.echo(f"Chunk: {result.chunk_index}")
        click.echo(f"Content preview: {result.content[:200]}...")


@main.command()
@click.pass_context
def stats(ctx: click.Context) -> None:
    """Show index statistics."""
    config = ctx.obj["config"]

    import chromadb

    chroma_client = chromadb.PersistentClient(path=str(config.chroma_path))

    try:
        collection = chroma_client.get_collection("obsidian_notes")
        count = collection.count()

        # Get unique folders and tags
        all_metadata = collection.get(include=["metadatas"])
        folders: set[str] = set()
        tags: set[str] = set()
        paths: set[str] = set()

        for meta in all_metadata["metadatas"]:
            paths.add(meta["path"])
            folders.add(meta.get("folder", ""))
            if meta.get("tags"):
                tags.update(meta["tags"].split(","))

        click.echo(f"\nIndex Statistics")
        click.echo(f"================")
        click.echo(f"Notes indexed: {len(paths)}")
        click.echo(f"Total chunks: {count}")
        click.echo(f"Folders: {', '.join(sorted(folders)) or '(none)'}")
        click.echo(f"Tags: {', '.join(sorted(tags)) or '(none)'}")
        click.echo(f"\nVault path: {config.vault_path}")
        click.echo(f"Index path: {config.chroma_path}")

    except Exception:
        click.echo("Index is empty. Run 'obsidian-rag index' first.")


if __name__ == "__main__":
    main()
