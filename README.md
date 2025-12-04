# Obsidian RAG

Semantic search for your Obsidian vault using local embeddings.

## Features

- **Local-only**: All processing happens on your machine. No data leaves your computer.
- **Semantic search**: Find notes by meaning, not just keywords.
- **Tag filtering**: Filter search results by tags extracted from frontmatter and inline hashtags.
- **Folder filtering**: Limit searches to specific folders.
- **MCP integration**: Works with Claude Code as an MCP server.
- **Incremental indexing**: Only re-indexes changed files.

## Installation

```bash
# Clone the repository
git clone https://github.com/robertn702/obsidian-rag.git
cd obsidian-rag

# Install with uv (recommended)
uv venv --python 3.12
uv pip install -e .

# Or with pip
pip install -e .
```

## Configuration

Create a config file at `~/.obsidian-rag/config.yaml`:

```yaml
vault_path: "~/path/to/your/obsidian/vault"
chroma_path: "~/.obsidian-rag/chroma"

embedding:
  model: "BAAI/bge-base-en-v1.5"
  device: "mps"  # Use "cpu" if not on Apple Silicon

chunking:
  target_size: 400
  overlap: 50
  min_size: 100

indexing:
  exclude_patterns:
    - ".obsidian/**"
    - ".trash/**"
    - ".*/**"

search:
  default_top_k: 5
  include_content: true
```

## CLI Usage

```bash
# Index your vault (first run takes a few minutes)
obsidian-rag index

# Rebuild index from scratch
obsidian-rag index --rebuild

# Search
obsidian-rag search "machine learning project ideas"
obsidian-rag search "meeting notes" --top-k 10 --dedupe

# Search with filters
obsidian-rag search "leverage ideas" --tag code-leverage
obsidian-rag search "project status" --folder "1 Projects"

# View index statistics
obsidian-rag stats
```

## MCP Server (Claude Code Integration)

Add to your Claude Code MCP configuration (`~/.claude/settings.json` or project `.mcp.json`):

```json
{
  "mcpServers": {
    "obsidian-rag": {
      "command": "obsidian-rag-mcp"
    }
  }
}
```

Or during development:

```json
{
  "mcpServers": {
    "obsidian-rag": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/obsidian-rag", "python", "-m", "obsidian_rag.mcp_server"]
    }
  }
}
```

### Available MCP Tools

- `search_notes`: Semantic search with optional tag/folder filters
- `read_note`: Read the full content of a note by path
- `sync_index`: Update the index with recent vault changes
- `index_stats`: Get statistics about the indexed vault

## How It Works

1. **Indexing**: Scans your vault for markdown files, extracts metadata (tags, frontmatter), chunks the content, and generates embeddings using a local model.

2. **Storage**: Embeddings are stored in a local ChromaDB database.

3. **Search**: Queries are embedded with the same model and compared against stored embeddings using cosine similarity.

## Requirements

- Python 3.11+
- ~500MB disk space for the embedding model
- ~100MB for a typical vault index

## License

MIT
