"""MCP server for Obsidian RAG."""

import asyncio

import chromadb
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from .config import load_config
from .indexer import Indexer
from .search import Searcher

server = Server("obsidian-rag")


@server.list_tools()
async def list_tools() -> list[Tool]:
    """List available tools."""
    return [
        Tool(
            name="search_notes",
            description=(
                "Search the user's Obsidian vault for notes semantically related to a query. "
                "Use this to find relevant personal notes, project documentation, meeting notes, "
                "ideas, or any other content in the vault. Returns the most relevant chunks "
                "with file paths and content previews. Supports filtering by tags and folder."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language search query describing what you're looking for",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default: 5, max: 20)",
                        "default": 5,
                    },
                    "dedupe_by_file": {
                        "type": "boolean",
                        "description": "If true, return only the best matching chunk per file",
                        "default": False,
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Filter to notes containing ANY of these tags. "
                            "Examples: ['code-leverage'], ['project', 'automation']"
                        ),
                    },
                    "folder": {
                        "type": "string",
                        "description": (
                            "Filter to notes in this top-level folder. "
                            "Examples: '1 Projects', '2 Areas', 'Journal', '4 Archives'"
                        ),
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="read_note",
            description=(
                "Read the full content of a specific note by its path. "
                "Use this after search_notes to get the complete content of a relevant note."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the note (as returned by search_notes)",
                    },
                },
                "required": ["path"],
            },
        ),
        Tool(
            name="sync_index",
            description=(
                "Synchronize the search index with the current state of the vault. "
                "Use this if the user mentions they've added or modified notes recently."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="index_stats",
            description=(
                "Get statistics about the indexed vault. "
                "Returns the number of notes indexed, total chunks, and available folders/tags."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Handle tool calls."""
    config = load_config()

    if name == "search_notes":
        searcher = Searcher(config)
        results = searcher.search(
            query=arguments["query"],
            top_k=min(arguments.get("top_k", 5), 20),
            dedupe_by_file=arguments.get("dedupe_by_file", False),
            tags=arguments.get("tags"),
            folder=arguments.get("folder"),
        )

        # Format results for Claude
        output = []
        for i, result in enumerate(results, 1):
            tags_str = f"**Tags:** {', '.join(result.tags)}\n" if result.tags else ""
            output.append(
                f"## Result {i} (relevance: {result.score:.2f})\n"
                f"**File:** {result.path}\n"
                f"**Folder:** {result.folder}\n"
                f"{tags_str}"
                f"**Chunk:** {result.chunk_index}\n\n"
                f"{result.content}\n"
            )

        return [
            TextContent(type="text", text="\n---\n".join(output) or "No results found.")
        ]

    elif name == "read_note":
        vault_path = config.vault_path
        note_path = vault_path / arguments["path"]

        if not note_path.exists():
            return [TextContent(type="text", text=f"Note not found: {arguments['path']}")]

        if not note_path.is_relative_to(vault_path):
            return [TextContent(type="text", text="Invalid path: must be within vault")]

        content = note_path.read_text(encoding="utf-8")
        return [TextContent(type="text", text=content)]

    elif name == "sync_index":
        indexer = Indexer(config)
        stats = indexer.sync()
        return [
            TextContent(
                type="text",
                text=(
                    f"Index synced: {stats['added']} added, {stats['updated']} updated, "
                    f"{stats['deleted']} deleted, {stats['unchanged']} unchanged"
                ),
            )
        ]

    elif name == "index_stats":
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

            return [
                TextContent(
                    type="text",
                    text=(
                        f"**Index Statistics**\n\n"
                        f"- **Notes indexed:** {len(paths)}\n"
                        f"- **Total chunks:** {count}\n"
                        f"- **Folders:** {', '.join(sorted(folders))}\n"
                        f"- **Tags:** {', '.join(sorted(tags)) or '(none)'}\n"
                    ),
                )
            ]
        except Exception:
            return [TextContent(type="text", text="Index is empty. Run sync_index first.")]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def run_server() -> None:
    """Run the MCP server."""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    """Entry point for the MCP server."""
    asyncio.run(run_server())


if __name__ == "__main__":
    main()
