"""A single-root client spawned for a nested project root is found under that root again.

``_get_or_spawn`` keys single-root servers by ``srv.resolve_root(...)`` (a nested ``package.json``
project), not the enclosing workspace root; ``resolve_server`` must look the running client up under
the same key, or every edit would re-probe the server's binary as if nothing were running.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

from agent.lsp import manager, servers
from tests.agent.lsp.test_service import check_edit

MOCK_SERVER = str(Path(__file__).parent / "_mock_lsp_server.py")


def test_nested_single_root_client_is_found_under_its_own_root(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    nested = repo / "package"
    nested.mkdir()
    (nested / "package.json").write_text("{}", encoding="utf-8")
    src = nested / "x.ts"
    src.write_text("const x = 1;\n", encoding="utf-8")
    monkeypatch.chdir(repo)

    original = next(s for s in servers.SERVERS if s.server_id == "typescript")
    assert original.resolve_root(str(src), str(repo)) == str(nested) and not original.multi_root
    builds = []

    def spawn(root, ctx):
        builds.append(root)
        return servers.SpawnSpec(command=[sys.executable, MOCK_SERVER], workspace_root=root, cwd=root,
                                 env={"MOCK_LSP_SCRIPT": "errors"}, initialization_options={})

    mocked = dataclasses.replace(original, build_spawn=spawn)
    monkeypatch.setattr(servers, "SERVERS", [mocked if s is original else s for s in servers.SERVERS])

    svc = manager.LSPService(enabled=True, wait_mode="document", wait_timeout=5, install_strategy="manual")
    try:
        check_edit(svc, src)
        assert list(svc._clients) == [("typescript", str(nested))]
        cold = len(builds)
        resolved = svc.resolve_server(str(src))
        assert resolved.runnable and resolved.root == str(nested)
        assert len(builds) == cold, "a running client's binary must not be probed again"
    finally:
        svc.shutdown()
