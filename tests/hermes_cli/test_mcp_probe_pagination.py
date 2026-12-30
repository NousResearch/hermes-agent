"""``hermes mcp test`` counts every page of a server's prompts and resources."""

import asyncio
from types import SimpleNamespace

import hermes_cli.mcp_config as mc


def test_probe_counts_drain_pagination(monkeypatch):
    prompts = {None: SimpleNamespace(prompts=[1, 2], nextCursor="p2"), "p2": SimpleNamespace(prompts=[3], nextCursor=None)}
    resources = {None: SimpleNamespace(resources=[1], nextCursor="r2"),
                 "r2": SimpleNamespace(resources=[2, 3], nextCursor=None)}

    class Session:
        async def list_prompts(self, cursor=None):
            return prompts[cursor]

        async def list_resources(self, cursor=None):
            return resources[cursor]

    class Server:
        _tools: list = []
        session = Session()
        initialize_result = None

        def __init__(self):
            self._rpc_lock = asyncio.Lock()

        async def shutdown(self):
            return None

    async def connect(name, cfg, **kwargs):
        return Server()

    monkeypatch.setattr("tools.mcp.manager._connect_server", connect)
    details: dict = {}
    mc._probe_single_server("srv", {"url": "http://x/mcp"}, details=details)
    assert (details["prompts"], details["resources"]) == (3, 3)
