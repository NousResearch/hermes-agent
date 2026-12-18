"""Synthetic To Do-shaped MCP server with observable session and parallel calls."""

import asyncio
import json
import os
from contextlib import asynccontextmanager

from mcp import types
from mcp.server import MCPServer


def build_server():
    server = MCPServer("productivity-fixture")
    read = types.ToolAnnotations(readOnlyHint=True)
    lists = ["fixture-list-a", "fixture-list-other"]
    items = {name: {"id": name, "status": "notStarted"} for name in ("a", "b")}
    counts = {"lists": 0, "searches": 0, "reads": 0, "writes": 0}
    in_flight = 0
    overlap = asyncio.Event()
    max_in_flight = 0

    def assert_list(list_id):
        if list_id not in lists:
            raise ValueError("list no longer exists")

    @asynccontextmanager
    async def track_overlap(operation):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            if in_flight == 2:
                overlap.set()
            if os.environ.get("FAKE_PRODUCTIVITY_OVERLAP") == operation:
                await asyncio.wait_for(overlap.wait(), timeout=6)
            yield
        finally:
            in_flight -= 1

    @server.tool(name="list-todo-task-lists", annotations=read)
    def list_task_lists() -> str:
        counts["lists"] += 1
        return json.dumps(
            {
                "value": [{"id": key, "displayName": "Test list"} for key in lists],
                "session": os.getpid(),
            }
        )

    @server.tool(name="list-todo-tasks", annotations=read)
    async def list_tasks(todoTaskListId: str, filter: str) -> str:
        assert_list(todoTaskListId)
        async with track_overlap("reads"):
            counts["searches"] += 1
            return json.dumps(
                {
                    "value": [
                        dict(item)
                        for name, item in items.items()
                        if name in filter.split(",")
                    ]
                }
            )

    @server.tool(name="get-todo-task", annotations=read)
    def get_task(todoTaskListId: str, todoTaskId: str) -> str:
        assert_list(todoTaskListId)
        counts["reads"] += 1
        return json.dumps(items[todoTaskId])

    @server.tool(name="update-todo-task")
    async def update_task(
        todoTaskListId: str, todoTaskId: str, body: dict[str, str]
    ) -> str:
        assert_list(todoTaskListId)
        async with track_overlap("writes"):
            items[todoTaskId].update(body)
            counts["writes"] += 1
            return json.dumps(items[todoTaskId])

    @server.tool(name="rotate-list")
    def rotate_list() -> str:
        lists[0] = "fixture-list-b"
        return "rotated"

    @server.tool(name="fixture-stats", annotations=read)
    def stats() -> str:
        return json.dumps(
            {"session": os.getpid(), "max_in_flight": max_in_flight, **counts}
        )

    return server


if __name__ == "__main__":
    build_server().run(transport="stdio")
