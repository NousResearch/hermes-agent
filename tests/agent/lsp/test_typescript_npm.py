"""tsserver's type fetcher runs the npm it is told about; PM's node carries none of its own."""

import pytest

import hermes_constants
from agent.lsp.servers import ServerContext, find_server_for_file


@pytest.mark.parametrize("trusted", [True, False])
def test_typescript_server_is_given_the_pinned_npm(tmp_path, monkeypatch, trusted):
    bin_dir = tmp_path / "node_modules" / ".bin"
    (tmp_path / "node_modules" / "typescript" / "lib").mkdir(parents=True)
    (tmp_path / "node_modules" / "typescript" / "lib" / "typescript.js").write_text("", encoding="utf-8")
    bin_dir.mkdir()
    server = bin_dir / "typescript-language-server"
    server.write_text("", encoding="utf-8")
    monkeypatch.setattr(hermes_constants, "find_node_executable", lambda name: f"/pinned/{name}")
    ctx = ServerContext(str(tmp_path), install_strategy="manual", trusted=trusted,
                        binary_overrides={"typescript": [str(server)]})

    spec = find_server_for_file("a.js").build_spawn(str(tmp_path), ctx)

    assert spec.initialization_options["npmLocation"] == "/pinned/npm"
