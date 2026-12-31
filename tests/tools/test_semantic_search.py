"""Tests for semantic search tool."""

import json
import os
import sqlite3
import tempfile

import pytest


class TestGetIndexDb:
    def test_hash_based_index_path(self, tmp_path):
        """Index path should use canonical-root hash, not basename."""
        from tools.semantic_search import _get_index_db

        db1 = _get_index_db("/work/a/myapp")
        db2 = _get_index_db("/work/b/myapp")
        # Different roots -> different DB files (no basename collision)
        assert db1 != db2

    def test_same_root_same_index(self, tmp_path):
        """Same root path should produce the same index."""
        from tools.semantic_search import _get_index_db

        db1 = _get_index_db("/work/a/myapp")
        db2 = _get_index_db("/work/a/myapp")
        assert db1 == db2

    def test_symlink_resolves(self, tmp_path):
        """Symlinked root should resolve to canonical path."""
        from tools.semantic_search import _get_index_db

        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real)

        db_real = _get_index_db(str(real))
        db_link = _get_index_db(str(link))
        assert db_real == db_link


class TestSensitiveFileExclusion:
    def test_env_files_excluded(self):
        from tools.semantic_search import _is_sensitive_file
        assert _is_sensitive_file(".env")
        assert _is_sensitive_file(".env.local")
        assert _is_sensitive_file(".env.production")

    def test_normal_files_allowed(self):
        from tools.semantic_search import _is_sensitive_file
        assert not _is_sensitive_file("main.py")
        assert not _is_sensitive_file("config.yaml")
        assert not _is_sensitive_file("README.md")


class TestChunkFile:
    def test_basic_chunking(self):
        from tools.semantic_search import _chunk_file
        content = "\n".join(f"line {i}" for i in range(100))
        chunks = _chunk_file(content, max_chars=200)
        assert len(chunks) > 1
        # All original lines present
        full = "\n".join(chunks)
        for i in range(100):
            assert f"line {i}" in full

    def test_small_content_single_chunk(self):
        from tools.semantic_search import _chunk_file
        chunks = _chunk_file("hello world")
        assert len(chunks) == 1
        assert chunks[0] == "hello world"


class TestClassifyQuery:
    def test_symbol_query(self):
        from tools.semantic_search import _classify_query
        result = _classify_query("find class FooBar")
        assert result["type"] == "symbol"
        assert result["target"] == "FooBar"

    def test_error_query(self):
        from tools.semantic_search import _classify_query
        result = _classify_query("error in auth flow")
        assert result["type"] == "error"

    def test_semantic_query(self):
        from tools.semantic_search import _classify_query
        result = _classify_query("how does the caching layer work")
        assert result["type"] == "semantic"


class TestSemanticSearchIndex:
    def test_index_mode(self, tmp_path):
        """Index mode should create DB and index files."""
        from tools.semantic_search import semantic_search

        # Create a test project
        project = tmp_path / "testproject"
        project.mkdir()
        (project / "main.py").write_text("def hello():\n    return 'world'")
        (project / ".env").write_text("SECRET=abc123")  # should be excluded

        result = json.loads(semantic_search(
            query="hello",
            project_root=str(project),
            mode="index",
        ))
        assert result["success"] is True
        assert result["stats"]["files_processed"] >= 1
        # .env file should NOT be indexed

    def test_index_excludes_sensitive_files(self, tmp_path):
        """Sensitive files should not be indexed."""
        from tools.semantic_search import _get_index_db, semantic_search

        project = tmp_path / "secrets_project"
        project.mkdir()
        (project / "app.py").write_text("import os")
        (project / ".env").write_text("SECRET_KEY=xyz")

        result = json.loads(semantic_search(
            query="secret",
            project_root=str(project),
            mode="index",
        ))
        assert result["success"] is True

        # Check that .env content is NOT in the index
        db = _get_index_db(str(project))
        conn = sqlite3.connect(db)
        cursor = conn.execute("SELECT text FROM chunks")
        all_text = " ".join(row[0] for row in cursor.fetchall())
        conn.close()
        assert "SECRET_KEY" not in all_text


class TestSemanticSearchHybrid:
    def test_hybrid_mode_returns_results(self, tmp_path):
        """Hybrid mode should return results without crashing."""
        from tools.semantic_search import semantic_search

        project = tmp_path / "hybrid_project"
        project.mkdir()
        (project / "auth.py").write_text(
            "def authenticate_user(username, password):\n"
            "    if not username:\n"
            "        raise ValueError('missing username')\n"
            "    return {'token': 'abc'}"
        )

        # Index first
        semantic_search(query="auth", project_root=str(project), mode="index")

        # Search
        result = json.loads(semantic_search(
            query="user login authentication",
            project_root=str(project),
            mode="hybrid",
        ))
        assert result["success"] is True
        assert result["mode"] == "hybrid"
        assert len(result["results"]) > 0


class TestRerankWithLlm:
    def test_rerank_survives_bad_json(self):
        """Reranker should not crash on unparseable LLM response."""
        from unittest.mock import patch, MagicMock
        from tools.semantic_search import _rerank_with_llm

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "not valid json"

        with patch("agent.auxiliary_client.call_llm", return_value=mock_response):
            candidates = [{"file": "a.py", "snippet": "code", "keyword_score": 0.5}]
            result = _rerank_with_llm("test query", candidates)
            # Should return candidates unchanged (no crash)
            assert len(result) == 1

    def test_rerank_extracts_content(self):
        """Reranker should extract .choices[0].message.content."""
        from unittest.mock import patch, MagicMock
        from tools.semantic_search import _rerank_with_llm

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps([
            {"index": 0, "score": 9, "reason": "perfect match"}
        ])

        with patch("agent.auxiliary_client.call_llm", return_value=mock_response):
            candidates = [{"file": "a.py", "snippet": "code", "keyword_score": 0.5}]
            result = _rerank_with_llm("test query", candidates)
            assert result[0]["relevance"] == 9
            assert result[0]["score"] == 0.9


class TestToolsetScope:
    """Re-scoped per review: opt-in `code_search` toolset, never in the core schema."""

    def test_opt_in_code_search_toolset_not_core(self):
        import tools.semantic_search
        from tools.toolsets import TOOLSETS, _HERMES_CORE_TOOLS, resolve_toolset

        assert "semantic_search" not in _HERMES_CORE_TOOLS
        assert "semantic_search" in TOOLSETS["code_search"]["tools"]
        assert "semantic_search" in resolve_toolset("code_search")
        assert "semantic_search" not in resolve_toolset("search")
        assert "semantic_search" not in resolve_toolset("hermes-cli")


class TestCredentialExclusion:
    def test_private_keys_pem_key_netrc_excluded(self):
        from tools.semantic_search import _is_sensitive_file
        for name in [
            "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "id_rsa.pub",
            "server.pem", "tls.key", "cert.p12", "bundle.pfx",
            ".netrc", "_netrc", ".pgpass", "zsh_history", ".bash_history",
            "ID_RSA", "SECRET.PEM", "TLS.KEY", ".envrc",
        ]:
            assert _is_sensitive_file(name), name
        assert not _is_sensitive_file("app.py")

    def test_indexed_db_never_contains_credentials(self, tmp_path):
        from tools.semantic_search import _get_index_db, semantic_search
        project = tmp_path / "credproj"
        project.mkdir()
        (project / "app.py").write_text("def main():\n    return 1\n")
        (project / "id_rsa").write_text("PRIVATEKEYDATA\n")
        (project / "id_ed25519").write_text("SSHPRIVATEKEYDATA\n")
        (project / "server.pem").write_text("PEMPRIVATEKEYDATA\n")
        (project / "tls.key").write_text("TLSKEYDATA\n")
        (project / ".netrc").write_text("machine example password netrcsecret\n")
        (project / ".pgpass").write_text("host:5432:db:user:pgsecret\n")

        result = json.loads(semantic_search(query="x", project_root=str(project), mode="index"))
        assert result["success"] is True
        assert result["stats"]["files_processed"] == 1

        db = _get_index_db(str(project))
        conn = sqlite3.connect(db)
        rows = conn.execute("SELECT file_path, text FROM chunks").fetchall()
        conn.close()
        assert {row[0] for row in rows} == {"app.py"}
        all_text = "\n".join(row[1] for row in rows)
        for secret in ("PRIVATEKEYDATA", "SSHPRIVATEKEYDATA", "PEMPRIVATEKEYDATA",
                       "TLSKEYDATA", "netrcsecret", "pgsecret"):
            assert secret not in all_text

        # Keyword search must not read/return credential files either.
        kw = json.loads(semantic_search(query="PRIVATEKEYDATA", project_root=str(project), mode="keyword"))
        assert kw["results"] == []


class TestStaleChunkPruning:
    def test_deleted_file_removed_after_rebuild(self, tmp_path):
        from tools.semantic_search import _get_index_db, semantic_search
        project = tmp_path / "prune_project"
        project.mkdir()
        (project / "keep.py").write_text("def keep_me():\n    return 'stable'\n")
        gone = project / "gone.py"
        gone.write_text("def gone_func():\n    return 'deleted_marker'\n")

        first = json.loads(semantic_search(query="x", project_root=str(project), mode="index"))
        assert first["stats"]["files_processed"] == 2

        gone.unlink()
        second = json.loads(semantic_search(query="x", project_root=str(project), mode="index"))
        assert second["stats"]["files_processed"] == 1
        assert second["stats"]["stale_files_pruned"] == 1

        db = _get_index_db(str(project))
        conn = sqlite3.connect(db)
        rows = conn.execute("SELECT file_path, text FROM chunks").fetchall()
        conn.close()
        assert {row[0] for row in rows} == {"keep.py"}
        assert all("deleted_marker" not in row[1] for row in rows)

    def test_file_becoming_sensitive_is_pruned(self, tmp_path):
        from tools.semantic_search import _get_index_db, semantic_search
        project = tmp_path / "prune_sensitive"
        project.mkdir()
        target = project / "notes.txt"
        target.write_text("ordinary notes\n")
        first = json.loads(semantic_search(query="x", project_root=str(project), mode="index"))
        assert first["stats"]["files_processed"] == 1
        # Same file renamed to a credential name: old row must be pruned on rebuild.
        target.unlink()
        (project / "secret.pem").write_text("PRIVATEKEYDATA\n")
        second = json.loads(semantic_search(query="x", project_root=str(project), mode="index"))
        assert second["stats"]["files_processed"] == 0
        assert second["stats"]["stale_files_pruned"] == 1
        db = _get_index_db(str(project))
        conn = sqlite3.connect(db)
        rows = conn.execute("SELECT file_path FROM chunks").fetchall()
        conn.close()
        assert rows == []


class TestRerankWindow:
    def test_low_keyword_chunk_beyond_first_batch_can_surface(self, tmp_path, monkeypatch):
        """20 chunks: the relevant one has zero keyword overlap and lands in the 2nd batch."""
        import re as _re
        from unittest.mock import MagicMock
        import agent.auxiliary_client as aux
        from tools.semantic_search import semantic_search

        project = tmp_path / "big_project"
        project.mkdir()
        for i in range(19):
            (project / f"a_{i:02d}_alpha.py").write_text(f"alpha filler content {i}\n")
        (project / "z_semantic.py").write_text("def celestially_aura():\n    return 'nebulaquasar'\n")

        idx = json.loads(semantic_search(query="alpha", project_root=str(project), mode="index"))
        assert idx["stats"]["files_processed"] == 20

        calls = []

        def fake_call_llm(*args, **kwargs):
            prompt = kwargs["messages"][0]["content"]
            calls.append(prompt)
            scores = []
            for m in _re.finditer(r"\[(\d+)\] ([^\n]+)\n(.*?)(?=\n\[\d+\] |\Z)", prompt, _re.DOTALL):
                scores.append({
                    "index": int(m.group(1)),
                    "score": 10 if "nebulaquasar" in m.group(3) else 1,
                    "reason": "test",
                })
            resp = MagicMock()
            resp.choices = [MagicMock()]
            resp.choices[0].message.content = json.dumps(scores)
            return resp

        monkeypatch.setattr(aux, "call_llm", fake_call_llm)
        data = json.loads(semantic_search(
            query="alpha", project_root=str(project), mode="hybrid", max_results=5,
        ))
        assert data["success"] is True
        assert len(calls) == 2  # 20 candidates reranked in batches of 15
        assert data["results"][0]["file"] == "z_semantic.py"

    def test_rerank_failure_logged_not_silent(self, monkeypatch, caplog):
        import logging
        from unittest.mock import MagicMock
        import agent.auxiliary_client as aux
        from tools.semantic_search import _rerank_with_llm

        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = "not valid json"
        monkeypatch.setattr(aux, "call_llm", lambda *a, **k: resp)
        candidates = [{"file": "a.py", "snippet": "code", "keyword_score": 0.5}]
        with caplog.at_level(logging.WARNING, logger="tools.semantic_search"):
            out = _rerank_with_llm("q", candidates)
        assert out == candidates and len(out) == 1
        assert "reranking failed" in caplog.text


class TestBoundedExcerptRerank:
    def test_late_match_in_chunk_reaches_reranker_and_keeps_source_line(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock
        import agent.auxiliary_client as aux
        from tools.semantic_search import semantic_search

        project = tmp_path / "late_project"
        project.mkdir()
        filler = "\n".join(f"value_{i} = {i}" for i in range(70))  # > 300 chars before the match
        late_line = filler.count("\n") + 2
        (project / "late.py").write_text(
            filler + "\ndef late_marker_identifier():\n    return 'late_token_xyz'\n"
        )
        idx = json.loads(semantic_search(
            query="late_marker_identifier", project_root=str(project), mode="index",
        ))
        assert idx["success"] is True

        prompts = []

        def fake_call_llm(*args, **kwargs):
            prompt = kwargs["messages"][0]["content"]
            prompts.append(prompt)
            resp = MagicMock()
            resp.choices = [MagicMock()]
            resp.choices[0].message.content = json.dumps([{
                "index": 0,
                "score": 10 if "late_marker_identifier" in prompt else 0,
                "reason": "test",
            }])
            return resp

        monkeypatch.setattr(aux, "call_llm", fake_call_llm)
        data = json.loads(semantic_search(
            query="late_marker_identifier", project_root=str(project), mode="hybrid", max_results=5,
        ))
        assert data["success"] is True
        assert prompts and any("late_marker_identifier" in p for p in prompts)
        assert data["results"][0]["file"] == "late.py"
        assert data["results"][0]["line"] == late_line
        assert len(data["results"][0]["snippet"]) <= 600


class TestBoundedIndexSearch:
    def test_reranker_receives_only_top_60_bounded_candidates(self, tmp_path, monkeypatch):
        import tools.semantic_search as ss

        project = tmp_path / "many_project"
        project.mkdir()
        for i in range(70):
            (project / f"file_{i:02d}.py").write_text(
                f"def func_{i}():\n    return 'common_token {i}'\n"
            )
        idx = json.loads(ss.semantic_search(query="common_token", project_root=str(project), mode="index"))
        assert idx["stats"]["files_processed"] == 70

        captured = {}

        def spy_rerank(query, candidates):
            captured["len"] = len(candidates)
            captured["max_snippet"] = max(len(c["snippet"]) for c in candidates)
            captured["has_text_key"] = any("text" in c for c in candidates)
            for c in candidates:
                c["score"] = c.get("keyword_score", 0)
            return candidates

        monkeypatch.setattr(ss, "_rerank_with_llm", spy_rerank)
        data = json.loads(ss.semantic_search(
            query="common_token", project_root=str(project), mode="hybrid", max_results=5,
        ))
        assert data["success"] is True
        assert captured["len"] == ss._MAX_RERANK_CANDIDATES == 60
        assert captured["max_snippet"] <= ss._EXCERPT_MAX_CHARS
        assert captured["has_text_key"] is False
        assert len(data["results"]) == 5


class TestTaskAwareRoots:
    def test_relative_root_resolves_against_task_not_process_cwd(self, tmp_path, monkeypatch):
        import terminal_backends.workspace_paths as wp
        from tools.semantic_search import semantic_search

        task_root = tmp_path / "task_project"
        task_root.mkdir()
        (task_root / "feature.py").write_text(
            "def task_relative_symbol():\n    return 'task_root_only'\n"
        )
        cwd_dir = tmp_path / "process_cwd"
        cwd_dir.mkdir()
        monkeypatch.chdir(cwd_dir)
        calls = []

        def fake_resolve(filepath, task_id="default"):
            calls.append((filepath, task_id))
            if filepath == "relative_project" and task_id == "task-A":
                return task_root
            raise AssertionError(f"unexpected resolve {filepath!r} for {task_id!r}")

        monkeypatch.setattr(wp, "_resolve_path_for_task", fake_resolve)
        indexed = json.loads(semantic_search(
            query="x", project_root="relative_project", mode="index", task_id="task-A",
        ))
        assert indexed["success"] is True
        assert calls == [("relative_project", "task-A")]
        found = json.loads(semantic_search(
            query="task_relative_symbol", project_root="relative_project",
            mode="keyword", task_id="task-A",
        ))
        assert found["success"] is True
        assert any(r["file"] == "feature.py" for r in found["results"])
        assert calls[-1] == ("relative_project", "task-A")

    def test_unsupported_backend_rejected_before_host_walk(self, tmp_path, monkeypatch):
        import tools.builtin.files.tool as file_tool
        from tools.semantic_search import semantic_search

        host_dir = tmp_path / "host_project"
        host_dir.mkdir()
        (host_dir / "host_only.py").write_text("def should_not_be_read(): pass\n")
        monkeypatch.setattr(file_tool, "_file_ops_uses_host_paths", lambda ops: False)
        monkeypatch.setattr(file_tool, "_get_file_ops", lambda task_id="default": object())
        res = json.loads(semantic_search(
            query="x", project_root=str(host_dir), mode="index", task_id="remote-task",
        ))
        assert res["success"] is False
        assert "requires a host-local terminal backend" in res["error"]


class TestRegistryDiscovery:
    def test_fresh_registry_discovers_and_dispatches_semantic_search(self, tmp_path):
        import os
        import subprocess
        import sys
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[2]
        home = tmp_path / "hermes_home"
        home.mkdir()
        env = dict(os.environ)
        env["HERMES_HOME"] = str(home)
        code = f'''
import json, sys
import tools.registry as reg
assert "tools.semantic_search" not in sys.modules, "module was imported before discovery"
imported = reg.discover_builtin_tools()
assert "tools.semantic_search" in imported, "semantic_search missing from _TOOL_MODULES discovery"
assert "tools.semantic_search" in sys.modules
entry = reg.registry.get_entry("semantic_search")
assert entry is not None and entry.toolset == "code_search"
out = json.loads(reg.registry.dispatch(
    "semantic_search",
    {{"query": "x", "project_root": {str(tmp_path)!r}, "mode": "index"}},
))
assert out["success"] is True, out
print("ok")
'''
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=str(repo_root), env=env,
            capture_output=True, text=True, timeout=240, check=False,
        )
        assert proc.returncode == 0, proc.stderr[-2000:] + proc.stdout[-2000:]
        assert "ok" in proc.stdout

    def test_code_search_in_configurable_and_default_off_lists(self):
        import tools.toolsets as ts
        configurable = {entry[0] for entry in ts.CONFIGURABLE_TOOLSETS}
        assert "code_search" in configurable
        assert "code_search" in ts._DEFAULT_OFF_TOOLSETS
        assert "embeddings" not in ts.TOOLSETS["code_search"]["description"].lower()
        assert "rerank" in ts.TOOLSETS["code_search"]["description"].lower()
