"""FastMCP server exposing exactly three hotel tools over stdio."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from mcp_server.tools import register_tools

mcp = FastMCP("HotelServiceMCP")
register_tools(mcp)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()