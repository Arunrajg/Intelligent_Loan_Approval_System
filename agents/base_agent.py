"""
Base agent class providing MCP + Anthropic SDK integration.
Implements the agentic loop: call Claude → execute MCP tools → repeat until done.
"""
import asyncio
import json
from typing import Any, Dict, List, Optional
import anthropic
from mcp import ClientSession
from mcp.client.sse import sse_client

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _mcp_tool_to_anthropic(tool) -> Dict[str, Any]:
    """Convert an MCP ToolInfo object to the Anthropic tool schema format."""
    return {
        "name": tool.name,
        "description": tool.description or f"Tool: {tool.name}",
        "input_schema": tool.inputSchema if hasattr(tool, "inputSchema") else {"type": "object", "properties": {}},
    }


def _extract_tool_result_text(result) -> str:
    """Extract text from an MCP CallToolResult."""
    if not result or not result.content:
        return "No result"
    parts = []
    for item in result.content:
        if hasattr(item, "text"):
            parts.append(item.text)
        else:
            parts.append(str(item))
    return "\n".join(parts)


class BaseAgent:
    """
    Base class for all loan approval agents.
    Connects to an MCP server via SSE, fetches tool definitions,
    then runs the Anthropic tool-use loop until the model returns a final answer.
    """

    def __init__(self, mcp_server_url: str, agent_name: str):
        self.mcp_server_url = mcp_server_url
        self.agent_name = agent_name
        self.client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        self.model = config.CLAUDE_MODEL
        self.max_tokens = 4096
        self.max_iterations = 10  # prevent runaway loops

    async def _run_async(self, system_prompt: str, user_message: str) -> str:
        async with sse_client(self.mcp_server_url) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                tools_result = await session.list_tools()
                tools = [_mcp_tool_to_anthropic(t) for t in tools_result.tools]

                messages: List[Dict[str, Any]] = [
                    {"role": "user", "content": user_message}
                ]

                for _ in range(self.max_iterations):
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=self.max_tokens,
                        system=system_prompt,
                        tools=tools,
                        messages=messages,
                    )

                    if response.stop_reason == "end_turn":
                        return "".join(
                            block.text
                            for block in response.content
                            if hasattr(block, "text")
                        )

                    if response.stop_reason == "tool_use":
                        messages.append(
                            {"role": "assistant", "content": response.content}
                        )

                        tool_results = []
                        for block in response.content:
                            if block.type == "tool_use":
                                try:
                                    mcp_result = await session.call_tool(
                                        block.name, block.input
                                    )
                                    result_text = _extract_tool_result_text(mcp_result)
                                except Exception as exc:
                                    result_text = f"Tool error: {exc}"

                                tool_results.append(
                                    {
                                        "type": "tool_result",
                                        "tool_use_id": block.id,
                                        "content": result_text,
                                    }
                                )

                        messages.append({"role": "user", "content": tool_results})
                    else:
                        # Unexpected stop reason – return whatever text we have
                        return "".join(
                            block.text
                            for block in response.content
                            if hasattr(block, "text")
                        )

                return "Agent reached maximum iterations without a final answer."

    def run(self, system_prompt: str, user_message: str) -> str:
        """Synchronous entry point – runs the async agent loop via asyncio.

        Uses get_running_loop() (not the deprecated get_event_loop()) so this
        works correctly whether called from a plain thread, an anyio worker
        thread (FastAPI sync endpoints), or a running asyncio context.
        """
        try:
            try:
                asyncio.get_running_loop()
                # A loop is already running in this thread (called from within
                # an async context). Delegate to a fresh thread so asyncio.run()
                # can create its own loop there without conflicts.
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(
                        asyncio.run, self._run_async(system_prompt, user_message)
                    )
                    return future.result(timeout=120)
            except RuntimeError:
                # No running loop in this thread (anyio worker thread or plain
                # sync context) – asyncio.run() creates its own loop cleanly.
                return asyncio.run(self._run_async(system_prompt, user_message))
        except Exception as exc:
            return f"Agent error: {exc}"
