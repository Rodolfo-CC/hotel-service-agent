"""Persistent MCP stdio client and CrewAI-compatible tool wrappers."""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Type

from crewai.tools import BaseTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field, PrivateAttr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALLOWED_TOOLS = frozenset(
    {
        "get_hotel_info",
        "list_menu_items",
        "place_simulated_order",
    }
)


def _extract_mcp_payload(call_result: Any) -> dict[str, Any]:
    """Normalize MCP CallToolResult content into a Python dictionary."""
    if getattr(call_result, "isError", False):
        text_parts = [
            getattr(item, "text", str(item))
            for item in getattr(call_result, "content", [])
        ]
        return {
            "status": "error",
            "code": "MCP_TOOL_ERROR",
            "message": " ".join(text_parts).strip() or "MCP tool returned an error.",
        }

    structured = getattr(call_result, "structuredContent", None)
    if isinstance(structured, dict):
        if "result" in structured and isinstance(structured["result"], dict):
            return structured["result"]
        return structured

    text_chunks = [
        item.text
        for item in getattr(call_result, "content", [])
        if getattr(item, "text", None)
    ]
    raw_text = "\n".join(text_chunks).strip()
    if not raw_text:
        return {"status": "empty", "message": "Empty response from MCP server."}

    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            return parsed
        return {"status": "ok", "data": parsed}
    except json.JSONDecodeError:
        return {"status": "ok", "text": raw_text}


class HotelMCPClient:
    """Manages a persistent stdio MCP session, tool discovery, and tool forwarding."""

    def __init__(
        self,
        command: str | None = None,
        args: list[str] | None = None,
        cwd: str | Path | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.command = command or sys.executable
        self.args = args if args is not None else ["-m", "mcp_server.server"]
        self.cwd = str(cwd or PROJECT_ROOT)
        self.timeout_seconds = float(
            timeout_seconds
            if timeout_seconds is not None
            else os.getenv("MCP_TIMEOUT_SECONDS", "30")
        )

        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[tuple[str, Any, asyncio.Future[Any]]] | None = None

        atexit.register(self.close)

    def _server_params(self) -> StdioServerParameters:
        return StdioServerParameters(
            command=self.command,
            args=self.args,
            env=os.environ.copy(),
            cwd=self.cwd,
        )

    def _ensure_loop_locked(self) -> asyncio.AbstractEventLoop:
        if self._loop is not None and self._loop.is_running():
            return self._loop

        ready = threading.Event()
        created_loop: list[asyncio.AbstractEventLoop] = []

        def _thread_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            created_loop.append(loop)
            ready.set()
            try:
                loop.run_forever()
            finally:
                loop.close()

        thread = threading.Thread(
            target=_thread_main,
            name="HotelMCPClientLoop",
            daemon=True,
        )
        thread.start()
        ready.wait(timeout=5.0)
        self._thread = thread
        self._loop = created_loop[0]
        return self._loop

    def _submit_locked(self, coro: Any) -> Any:
        loop = self._ensure_loop_locked()
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return future.result(timeout=self.timeout_seconds + 5.0)
        except TimeoutError:
            future.cancel()
            raise

    async def _session_worker(
        self,
        queue: asyncio.Queue[tuple[str, Any, asyncio.Future[Any]]],
        ready_fut: asyncio.Future[None],
    ) -> None:
        """Keep one stdio_client + ClientSession open in a single asyncio task."""
        try:
            async with stdio_client(
                self._server_params(),
                errlog=subprocess.DEVNULL,
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await asyncio.wait_for(
                        session.initialize(),
                        timeout=self.timeout_seconds,
                    )
                    if not ready_fut.done():
                        ready_fut.set_result(None)

                    while True:
                        op, payload, result_fut = await queue.get()
                        if op == "close":
                            if not result_fut.done():
                                result_fut.set_result(None)
                            break

                        try:
                            if op == "list_tools":
                                response = await asyncio.wait_for(
                                    session.list_tools(),
                                    timeout=self.timeout_seconds,
                                )
                                tools = [
                                    {
                                        "name": tool.name,
                                        "description": tool.description or "",
                                        "input_schema": getattr(
                                            tool, "inputSchema", {}
                                        ),
                                    }
                                    for tool in response.tools
                                ]
                                if not result_fut.done():
                                    result_fut.set_result(tools)
                            elif op == "call_tool":
                                tool_name, arguments = payload
                                response = await asyncio.wait_for(
                                    session.call_tool(
                                        tool_name, arguments=arguments
                                    ),
                                    timeout=self.timeout_seconds,
                                )
                                if not result_fut.done():
                                    result_fut.set_result(
                                        _extract_mcp_payload(response)
                                    )
                            else:
                                raise ValueError(f"Unsupported MCP operation: {op}")
                        except BaseException as exc:
                            if not result_fut.done():
                                result_fut.set_exception(exc)
                            break
        except BaseException as exc:
            if not ready_fut.done():
                ready_fut.set_exception(exc)
        finally:
            while not queue.empty():
                try:
                    op, _, pending_fut = queue.get_nowait()
                    if op == "close":
                        # Close waits for the worker task, not this sentinel future.
                        pending_fut.cancel()
                    elif not pending_fut.done():
                        pending_fut.set_exception(
                            ConnectionError("MCP stdio session closed.")
                        )
                except Exception:
                    break
            if self._queue is queue:
                self._queue = None
            if self._worker_task is asyncio.current_task():
                self._worker_task = None

    async def _start_worker_async(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any, asyncio.Future[Any]]] = asyncio.Queue()
        ready_fut: asyncio.Future[None] = loop.create_future()
        self._queue = queue
        self._worker_task = asyncio.create_task(
            self._session_worker(queue, ready_fut)
        )
        await ready_fut

    async def _dispatch_async(self, op: str, payload: Any = None) -> Any:
        if (
            self._worker_task is None
            or self._worker_task.done()
            or self._queue is None
        ):
            await self._start_worker_async()
        assert self._queue is not None
        loop = asyncio.get_running_loop()
        result_fut: asyncio.Future[Any] = loop.create_future()
        await self._queue.put((op, payload, result_fut))
        return await result_fut

    async def _close_worker_async(self) -> None:
        task = self._worker_task
        queue = self._queue
        self._worker_task = None
        self._queue = None
        if task is None or task.done():
            return
        if queue is not None:
            loop = asyncio.get_running_loop()
            done_fut: asyncio.Future[None] = loop.create_future()
            await queue.put(("close", None, done_fut))
        try:
            await asyncio.wait_for(task, timeout=3.0)
        except Exception:
            task.cancel()
            try:
                await task
            except BaseException:
                pass

    def start(self) -> None:
        """Eagerly start and initialize the persistent stdio MCP session."""
        with self._lock:
            self._submit_locked(self._start_worker_async())

    def close(self) -> None:
        """Gracefully close the persistent stdio session and stop the background loop."""
        with self._lock:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None

            if loop is not None and loop.is_running():
                try:
                    future = asyncio.run_coroutine_threadsafe(
                        self._close_worker_async(), loop
                    )
                    future.result(timeout=4.0)
                except Exception:
                    pass
                try:
                    loop.call_soon_threadsafe(loop.stop)
                except Exception:
                    pass

            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)

    def __enter__(self) -> "HotelMCPClient":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def discover_tools(self) -> list[dict[str, Any]]:
        """Discover tools exposed by the stdio MCP server and verify the allowed set."""
        try:
            with self._lock:
                tools = self._submit_locked(self._dispatch_async("list_tools"))
        except (asyncio.TimeoutError, TimeoutError) as exc:
            raise TimeoutError(
                f"Timed out discovering MCP tools after {self.timeout_seconds}s."
            ) from exc
        except Exception as exc:
            raise ConnectionError(
                f"Failed to connect to MCP server over stdio: {type(exc).__name__}"
            ) from exc

        discovered_names = {tool["name"] for tool in tools}
        if discovered_names != ALLOWED_TOOLS:
            raise RuntimeError(
                f"Expected MCP tools {sorted(ALLOWED_TOOLS)}, "
                f"but server exposed {sorted(discovered_names)}."
            )
        return tools

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Forward a tool call to the real MCP server over stdio with error normalization."""
        if tool_name not in ALLOWED_TOOLS:
            return {
                "status": "error",
                "code": "TOOL_NOT_ALLOWED",
                "message": f"Tool '{tool_name}' is not in the allowed MCP tool list.",
            }

        try:
            with self._lock:
                return self._submit_locked(
                    self._dispatch_async("call_tool", (tool_name, arguments or {}))
                )
        except (asyncio.TimeoutError, TimeoutError):
            return {
                "status": "error",
                "code": "MCP_TIMEOUT",
                "message": (
                    f"The hotel tool service timed out after {self.timeout_seconds:.0f} seconds."
                ),
            }
        except Exception:
            return {
                "status": "error",
                "code": "MCP_CONNECTION_ERROR",
                "message": "Unable to reach the local MCP tool server.",
            }

    def get_crewai_tools(self, verify_discovery: bool = True) -> dict[str, BaseTool]:
        """Return a name-to-wrapper mapping of the three CrewAI-compatible MCP tools."""
        if verify_discovery:
            self.discover_tools()

        return {
            "get_hotel_info": GetHotelInfoMCPTool(client=self),
            "list_menu_items": ListMenuItemsMCPTool(client=self),
            "place_simulated_order": PlaceSimulatedOrderMCPTool(client=self),
        }


# --- CrewAI-compatible BaseTool wrappers ---


class GetHotelInfoArgs(BaseModel):
    query: str = Field(
        ...,
        description=(
            "A clear, standalone question about hotel facilities, rooms, rates, "
            "breakfast, transport, policies, or weather when available."
        ),
    )


class ListMenuItemsArgs(BaseModel):
    """No arguments required."""


class PlaceSimulatedOrderArgs(BaseModel):
    room_number: str = Field(
        ...,
        description="Guest room number provided by the guest (e.g., '204').",
    )
    item_id: str = Field(
        ...,
        description="Exact item_id from list_menu_items (e.g., 'club_sandwich').",
    )
    quantity: int = Field(
        ...,
        description="Positive integer quantity requested by the guest.",
    )


class GetHotelInfoMCPTool(BaseTool):
    name: str = "get_hotel_info"
    description: str = (
        "Retrieve verified hotel information (facilities, rooms, rates, breakfast, "
        "transport, policies, or weather when available) from the MCP server. "
        "Returns JSON with status, context, and sources."
    )
    args_schema: Type[BaseModel] = GetHotelInfoArgs
    _client: HotelMCPClient = PrivateAttr()

    def __init__(self, client: HotelMCPClient, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client = client

    def _run(self, query: str) -> str:
        result = self._client.call_tool("get_hotel_info", {"query": query})
        return json.dumps(result, ensure_ascii=False)


class ListMenuItemsMCPTool(BaseTool):
    name: str = "list_menu_items"
    description: str = (
        "Retrieve the complete room-service menu from the MCP server, including "
        "item_id, name, price, and availability for every dish."
    )
    args_schema: Type[BaseModel] = ListMenuItemsArgs
    _client: HotelMCPClient = PrivateAttr()

    def __init__(self, client: HotelMCPClient, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client = client

    def _run(self) -> str:
        result = self._client.call_tool("list_menu_items", {})
        return json.dumps(result, ensure_ascii=False)


class PlaceSimulatedOrderMCPTool(BaseTool):
    name: str = "place_simulated_order"
    description: str = (
        "Submit a simulated room-service order to the MCP server. Requires "
        "room_number, exact item_id from list_menu_items, and a positive integer quantity. "
        "Returns JSON with status 'SIMULATED' or an error code."
    )
    args_schema: Type[BaseModel] = PlaceSimulatedOrderArgs
    _client: HotelMCPClient = PrivateAttr()

    def __init__(self, client: HotelMCPClient, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client = client

    def _run(self, room_number: str, item_id: str, quantity: int) -> str:
        result = self._client.call_tool(
            "place_simulated_order",
            {
                "room_number": str(room_number),
                "item_id": str(item_id),
                "quantity": int(quantity),
            },
        )
        return json.dumps(result, ensure_ascii=False)