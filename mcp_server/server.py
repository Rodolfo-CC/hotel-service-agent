"""FastMCP server exposing exactly three hotel tools over stdio."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from mcp_server.tools import register_tools

mcp = FastMCP("HotelServiceMCP")
register_tools(mcp)


def main() -> None:
    # Load Chroma/NumPy on the main thread before Windows stdio workers start.
    # The hotel tool still runs blocking retrieval in a worker thread.
    import chromadb  # noqa: F401

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()