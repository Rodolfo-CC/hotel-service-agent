"""Offline regression tests for Member A. No API calls or orders."""
import asyncio
import contextlib
import io
import os
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from agents import inquiry_agent
from mcp_server import tools
from rag import retrieve
from rag.rewrite_query import rewrite_query


class HotelTests(unittest.TestCase):
    def test_distance_cutoff_and_source(self):
        collection = Mock()
        collection.count.return_value = 2
        collection.query.return_value = {
            "documents": [["pool evidence", "irrelevant"]],
            "metadatas": [[{"source": "facilities.txt"}, {"source": "other.txt"}]],
            "distances": [[0.75, 0.76]],
        }
        with patch.object(retrieve, "get_retriever", return_value=collection):
            r = retrieve.retrieve_hotel_context("pool", embedder=lambda _: [[0.1]], max_distance=0.75)
        self.assertEqual(r, {"status": "ok", "passages": [{"text": "pool evidence", "source": "facilities.txt"}]})
        self.assertEqual(collection.query.call_args.kwargs["n_results"], 2)

    def test_rewrite_falls_back_on_provider_error(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-only", "LLM_PROVIDER": "openrouter"}), \
                patch("rag.rewrite_query.OpenAI", side_effect=TimeoutError):
            self.assertEqual(rewrite_query(" When does it close? ", [{"role": "user", "content": "pool hours"}]), "When does it close?")

    def test_retrieval_and_model_errors_are_friendly(self):
        tool = Mock()
        tool.run.return_value = {"status": "error", "code": "MCP_TIMEOUT"}
        self.assertIn("temporarily unavailable", inquiry_agent.run_inquiry_agent("Pool?", [], tool))
        tool.run.return_value = {"status": "ok", "context": "Pool hours", "sources": ["facilities.txt"]}
        with patch.object(inquiry_agent, "build_inquiry_agent"), \
                patch.object(inquiry_agent, "Task"), \
                patch.object(inquiry_agent, "Crew") as crew, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            crew.return_value.kickoff.side_effect = TimeoutError("test exception detail")
            self.assertIn("temporarily unavailable", inquiry_agent.run_inquiry_agent("Pool?", [], tool))
            self.assertIn("TimeoutError", err.getvalue())
            self.assertNotIn("test exception detail", err.getvalue())

    def test_transport_is_not_weather_and_live_weather_integration(self):
        self.assertFalse(tools._is_weather_query("Where is the train station?"))
        self.assertTrue(tools._is_weather_query("Will it rain?"))
        reading = {"status": "ok", "location": "Macao", "condition": "Clear sky", "source": "Open-Meteo"}
        with patch.object(tools, "get_weather", return_value=reading), \
                patch.object(tools, "retrieve_hotel_context", return_value={"status": "empty"}):
            result = tools.get_hotel_info_handler("What is the weather?")
        self.assertIn("Live weather", result["context"])
        self.assertEqual(result["sources"], ["Open-Meteo"])

    def test_outbound_only_shuttle_does_not_imply_airport_pickup(self):
        evidence = inquiry_agent._CURRENT_OUTBOUND_EVIDENCE
        tool = Mock()
        tool.run.return_value = {"status": "ok", "context": evidence, "sources": ["transport.txt"]}
        with patch.object(inquiry_agent, "build_inquiry_agent") as build:
            answer = inquiry_agent.run_inquiry_agent("How do I get to the hotel from the airport?", [], tool)
            build.assert_not_called()
        self.assertIn("couldn't confirm", answer)
        self.assertIn("transport.txt", answer)
        self.assertIsNone(inquiry_agent._unconfirmed_arrival_shuttle("How often does the shuttle leave for the airport?", evidence))
        self.assertIsNone(inquiry_agent._unconfirmed_arrival_shuttle("Shuttle from the airport?", evidence + " Airport pickups are available."))

    def test_stdio_timeout_then_shutdown_and_reconnect(self):
        # This local subprocess exposes no real data and never calls a provider.
        code = """
from mcp_client.client import HotelMCPClient
server = '''
import asyncio
import os
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("test")
@mcp.tool()
async def get_hotel_info(query: str) -> dict:
    if query == "disconnect":
        os._exit(1)
    if query == "slow":
        await asyncio.sleep(15)
    return {"status": "ok"}
mcp.run(transport="stdio")
'''
c = HotelMCPClient(args=["-c", server], timeout_seconds=5)
with c:
    assert c.call_tool("get_hotel_info", {"query": "slow"})["code"] == "MCP_TIMEOUT"
with c:
    assert c.call_tool("get_hotel_info", {"query": "ok"})["status"] == "ok"
    assert c.call_tool("get_hotel_info", {"query": "disconnect"})["code"] == "MCP_CONNECTION_ERROR"
"""
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=40)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Future exception was never retrieved", result.stderr)
        self.assertNotIn("Task was destroyed", result.stderr)


if __name__ == "__main__":
    unittest.main()
