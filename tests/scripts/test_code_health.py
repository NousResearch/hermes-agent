"""Invariants of the code-health ratchet (scripts/code_health), on a real git repo + pinned ruff."""

from __future__ import annotations

import ast
from difflib import SequenceMatcher
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.code_health import basecache, gitio, replay, ruff_runner, ts_measure
from scripts.code_health.cli import run
from scripts.code_health.compare import _matching_blocks_for_hits, compare, module_renames
from scripts.code_health.config import RULES, rule_applies
from scripts.code_health.measure import (
    Measurer,
    _base_applies,
    _executable_lines,
    _scan_python_comments,
)
from scripts.code_health.report import apply_allows
from scripts.code_health.ruff_runner import resolve_ruff

REPO = Path(__file__).resolve().parents[2]
_LEGACY = "def legacy(x):\n" + "".join(f"    if x == {i}:\n        return {i}\n" for i in range(21))
_SWALLOW = "def other():\n    try:\n        pass\n    except Exception:\n        pass\n"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                          text=True, encoding="utf-8", timeout=60).stdout.strip()


def _commit(repo: Path, files: dict[str, str | None]) -> str:
    for rel, text in files.items():
        path = repo / rel
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "step")
    return _git(repo, "rev-parse", "HEAD")


def _repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    (repo / "scripts" / "ci").mkdir(parents=True)
    shutil.copy(REPO / "pyproject.toml", repo / "pyproject.toml")
    shutil.copy(REPO / "scripts/ci/profile_scope_patterns.json", repo / "scripts/ci/")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    return repo, _commit(repo, {"pkg/a.py": _LEGACY + "\n\n" + _SWALLOW})


def _verdict(repo: Path, base: str, files: dict[str, str | None], capsys) -> tuple[int, str]:
    head = _commit(repo, files)
    code = run(repo, base, head)
    out = capsys.readouterr().out
    _git(repo, "reset", "-q", "--hard", base)
    return code, out


def test_ratchet_blocks_growth_new_and_swapped_violations(tmp_path, capsys):
    repo, base = _repo(tmp_path)
    legacy_plus = _LEGACY + "    if x == 99:\n        return 99\n"
    ok = _LEGACY + "\n\n" + _SWALLOW + "\n\ndef added():\n    return 1\n"
    grown = legacy_plus + "\n\n" + _SWALLOW
    fresh = _SWALLOW.replace("pass\n", "return 2\n", 1).replace("other", "fresh")
    swapped = _LEGACY + "\n\ndef other():\n    return 1\n\n\n" + fresh

    assert _verdict(repo, base, {"pkg/a.py": ok}, capsys)[0] == 0  # legacy debt never blocks
    code, out = _verdict(repo, base, {"pkg/a.py": grown}, capsys)
    assert code == 1 and "legacy" in out and "CC 23 > 22" in out
    code, out = _verdict(repo, base, {"pkg/a.py": swapped}, capsys)
    assert code == 1 and "BLE001" in out and "fresh" in out  # fixing one doesn't buy another
    traded = {"pkg/a.py": _LEGACY, "pkg/b.py": fresh}
    code, out = _verdict(repo, base, traded, capsys)
    assert code == 1 and "fresh" in out  # deleting a violation never pays for an unrelated one


def test_enforcement_switch_is_read_from_the_base(tmp_path, capsys):
    repo, base = _repo(tmp_path)
    grown = _LEGACY + "    if x == 99:\n        return 99\n\n\n" + _SWALLOW
    switch = "scripts/code_health/config.py"
    # A PR cannot relax its own check: the switch it commits is not the one that applies.
    assert _verdict(repo, base, {"pkg/a.py": grown, switch: 'ENFORCEMENT = "off"\n'}, capsys)[0] == 1
    for mode, expected in (("advisory", 0), ("off", 0), ("blocking", 1)):
        main_tip = _commit(repo, {switch: f'ENFORCEMENT = "{mode}"\n'})
        code, out = _verdict(repo, main_tip, {"pkg/a.py": grown}, capsys)
        assert code == expected, (mode, out)
        assert ("CC 23 > 22" in out) == (mode != "off"), (mode, out)


def test_moved_code_keeps_its_cap(tmp_path, capsys):
    repo, base = _repo(tmp_path)
    for split in ({"pkg/a.py": _SWALLOW, "pkg/a_legacy.py": _LEGACY},
                  {"pkg/a.py": _LEGACY, "pkg/a_swallow.py": _SWALLOW}):  # hits move with their unit
        code, out = _verdict(repo, base, dict(split), capsys)
        assert code == 0, out
    renamed: dict[str, str | None] = {"pkg/a.py": None, "pkg/b.py": _LEGACY + "\n\n" + _SWALLOW}
    code, out = _verdict(repo, base, renamed, capsys)
    assert code == 0, out


_MOVES_X = {"hermes_agent/compat/moves.py": 'MOVES: dict[str, str] = {"x": "hermes_agent.x"}\n'}
_SPAWN = 'import subprocess\n\n\ndef f():\n    return subprocess.run(["python", "hermes_agent/x/tool.py"])\n'


def test_old_violation_stays_old_when_the_base_already_names_a_moved_module_new(tmp_path, capsys):
    # A stacked PR is judged against the previous chunk, whose files already name earlier-moved
    # modules the new way: the head's MOVES must not make an old violation on such a line new.
    repo, _ = _repo(tmp_path)
    base = _commit(repo, {**_MOVES_X, "pkg/m.py": _SPAWN + "\n\ndef g():\n    return 1\n"})
    code, out = _verdict(repo, base, {"pkg/m.py": _SPAWN + "\n\ndef g():\n    return 2\n"}, capsys)
    assert code == 0, out
    fresh = _SPAWN + "\n\ndef h():\n    return subprocess.run([\"python\", \"hermes_agent/x/other.py\"])\n"
    code, out = _verdict(repo, base, {"pkg/m.py": fresh}, capsys)
    assert code == 1 and "pkg/m.py:9" in out and "pkg/m.py:5" not in out, out


def test_a_module_moved_twice_is_paired_with_its_last_path_not_the_generated_file(tmp_path):
    # cli.py moved to hermes_agent/cli.py earlier and left a generated file at cli.py; renaming the
    # module again must still compare it with hermes_agent/cli.py, not with that small file.
    repo, _ = _repo(tmp_path)
    attrs = "# BEGIN shims (generated by scripts/move/generate_shims.py; do not edit)\n/cli.py linguist-generated\n# END shims\n"
    moves = 'MOVES: dict[str, str] = {{"cli": "hermes_agent.{}"}}\n'
    base = _commit(repo, {".gitattributes": attrs, "hermes_agent/compat/moves.py": moves.format("cli"),
                          "hermes_agent/cli.py": _LEGACY, "cli.py": "from hermes_agent.cli import *\n"})
    head = _commit(repo, {"hermes_agent/compat/moves.py": moves.format("repl"), "hermes_agent/cli.py": None,
                          "hermes_agent/repl.py": _LEGACY, "cli.py": "from hermes_agent.repl import *\n"})

    changes = gitio.changed_files(repo, base, head)
    assert gitio.Change("R", "hermes_agent/cli.py", "hermes_agent/repl.py") in changes, changes


_RUN = "import subprocess\n\n\ndef f(cmd):\n    return subprocess.run(cmd{})\n"
_PROC = "import asyncio\n\n\nasync def f(cmd):\n    proc = await asyncio.create_subprocess_exec(*cmd)\n{}\n"
_TWO_RUNS = "import subprocess\n\n\ndef f(a, b):\n    subprocess.run(a){}\n    subprocess.run(b){}\n"
_ENV = "import os\n\n{}\n"
_EXCEPT = "    try:\n        pass\n    except Exception:\n        pass\n"


_STUB = {"pkg/b.py": "def legacy(x):\n    return x\n"}


@pytest.mark.parametrize("extra_base, files, blocks", [
    # one base unit is credit for one head unit: a copy of unchanged debt is new debt
    ({}, {"pkg/a.py": _LEGACY + "\n\n" + _SWALLOW + "\n\n" + _LEGACY.replace("legacy", "copied")}, True),
    # a file rename re-keys each old hit once, so a second swallow in that function is new
    ({}, {"pkg/a.py": None, "pkg/b.py": _LEGACY + "\n\n" + _SWALLOW + _EXCEPT}, True),
    # a function moved over a same-name stub keeps its own cap, not the stub's
    (_STUB, {"pkg/a.py": _SWALLOW, "pkg/b.py": _LEGACY}, False),
    ({}, {"pkg/p.py": _RUN.format(", timeout=None")}, True),  # a disabled deadline is no deadline
    ({}, {"pkg/p.py": _RUN.format(", **{}")}, True),
    ({}, {"pkg/p.py": _PROC.format("    return await asyncio.wait_for(proc.communicate(), None)")}, True),
    ({}, {"pkg/p.py": _PROC.format("    async with asyncio.timeout(1):\n        return await proc.communicate()")}, False),
    # an allow directive inside a string literal waives nothing
    ({}, {"pkg/p.py": _RUN.format("").replace("    return", "    print('health: allow HX006 -- doc')\n    return")}, True),
    ({}, {"pkg/c.py": _ENV.format("if __name__ != '__main__':\n    CACHED = os.getenv('PATH')")}, True),
    ({}, {"pkg/c.py": _ENV.format("for _ in range(1):\n    CACHED = os.getenv('PATH')")}, True),
    ({}, {"pkg/c.py": _ENV.format("current = lambda: os.getenv('PATH')")}, False),  # deferred read
    ({}, {"pkg/c.py": _ENV.format("current = lambda p=os.getenv('PATH'): p")}, True),  # eager default
    ({}, {"pkg/c.py": _ENV.format("with open(os.getenv('PATH', 'x'), encoding='utf-8') as fh:\n    pass")}, True),
    ({}, {"pkg/c.py": _ENV.format("current = (os.getenv('PATH') for _ in range(1))")}, False),
    # a coroutine defined inside the deadline runs after it, so it is not bounded by it
    ({}, {"pkg/p.py": _PROC.format("    async with asyncio.timeout(1):\n        async def later():\n"
                                   "            return await proc.communicate()\n    return later")}, True),
    ({}, {"pkg/p.py": _PROC.format("    return await asyncio.wait_for(fut=proc.communicate(), timeout=1)")}, False),
    # a BOM reads the same from git and from disk, so a new BOM file's debt is still measured
    ({}, {"pkg/bom.py": "\ufeff" + _LEGACY}, True),
    # after kill(), a sync wait() is bounded by SIGKILL; communicate() and asyncio's wait() block
    # while a grandchild holds the pipe (measured), so those stay flagged
    *(({}, {"pkg/k.py": "import subprocess\n\n\ndef f(c):\n    proc = subprocess.Popen(c)\n"
            f"    try:\n        proc.wait(timeout=1)\n    except subprocess.TimeoutExpired:\n"
            f"        proc.kill()\n        {tail}\n"}, blocked)
      for tail, blocked in (("proc.wait()", False), ("proc.communicate()", True))),
    ({}, {"pkg/k.py": _PROC.format("    proc.kill()\n    await proc.wait()")}, True),
    # rules see through import aliases and require the real asyncio deadline API
    ({}, {"pkg/c.py": "from subprocess import run as execute\n\n\ndef f(c):\n    return execute(c)\n"}, True),
    ({}, {"pkg/c.py": "def run(c):\n    return c\n\n\ndef f(c):\n    return run(c)\n"}, False),
    ({}, {"pkg/p.py": "async def wait_for(aw, t):\n    return await aw\n\n\n"
          + _PROC.format("    return await wait_for(proc.communicate(), 1)")}, True),
    ({}, {"pkg/c.py": "def f(client):\n    return client.communicate()\n"}, False),
    ({}, {"pkg/p.py": _PROC.format("    return await asyncio.wait_for(proc.wait(), float('inf'))")}, True),
    # writes introduce a HERMES_* name too; bool() of a raw env string is HX010
    ({}, {"pkg/c.py": _ENV.format("os.environ['HERMES_BRAND_NEW'] = '1'")}, True),
    ({}, {"pkg/c.py": _ENV.format("FLAG = bool(os.environ['PATH'])")}, True),
    # an inline allow covers its own line only; removing an allow keeps the debt existing
    ({}, {"pkg/p.py": _TWO_RUNS.format("  # health: allow HX006 -- x", "")}, True),
    ({"pkg/p.py": _TWO_RUNS.format("  # health: allow HX006 -- x", "  # health: allow HX006 -- y")},
     {"pkg/p.py": _TWO_RUNS.format("", "")}, False),
    # an identical violation moved past unrelated code is a new occurrence
    ({"pkg/a.py": _LEGACY + "\n\n" + _SWALLOW.replace("pass\n    except", "a()\n    except")
      + "    b()\n    c()\n    d()\n"},
     {"pkg/a.py": _LEGACY + "\n\n" + "def other():\n    a()\n    b()\n    c()\n    d()\n"
      "    try:\n        pass\n    except Exception:\n        pass\n"}, True),
    # a recursive function renamed with its self-calls keeps its cap
    ({}, {"pkg/a.py": (_LEGACY + "    return legacy(x - 1)\n").replace("legacy", "walk") + "\n\n" + _SWALLOW}, True),
    ({"pkg/a.py": _LEGACY + "    return legacy(x - 1)\n\n\n" + _SWALLOW},
     {"pkg/a.py": (_LEGACY + "    return legacy(x - 1)\n").replace("legacy", "walk") + "\n\n" + _SWALLOW}, False),
    # an over-cap file may not grow, and an unparseable file never passes
    ({"pkg/big.py": "V = 0\n" * 2001}, {"pkg/big.py": "V = 0\n" * 2002}, True),
    ({}, {"pkg/c.py": "def f(:\n    pass\n"}, True),
])
def test_verdicts_follow_ownership_deadlines_and_import_execution(tmp_path, capsys, extra_base, files, blocks):
    repo, base = _repo(tmp_path)
    if extra_base:
        base = _commit(repo, extra_base)
    code, out = _verdict(repo, base, files, capsys)
    assert code == (1 if blocks else 0), out


# --- replay: a range it could not measure is reported and fails the run, never counted clean ---


def test_replay_reports_unmeasured_prs_and_fails(tmp_path, monkeypatch, capsys):
    repo, _base = _repo(tmp_path)
    head = _commit(repo, {"pkg/b.py": _SWALLOW.replace("other", "fresh")})

    def pr(number: int, oid: str) -> dict:
        return {"number": number, "title": f"pr {number}", "mergeCommit": {"oid": oid},
                "commits": {"totalCount": 1, "nodes": [{"commit": {"messageHeadline": "elsewhere"}}]}}

    # #2's merge commit is not in the clone: building the manifest cannot resolve its range
    monkeypatch.setattr(replay, "merged_prs", lambda *_: [pr(1, head), pr(2, "1" * 40)])
    monkeypatch.chdir(repo)
    out_dir = tmp_path / "out"
    assert replay.main(["--merged", "2026-09-01..2026-09-30", "--out", str(out_dir)]) == 1
    out = capsys.readouterr().out
    assert "1 of 1 measured PRs had at least one blocking finding" in out, out
    assert "1 of 2 PRs could not be measured: #2" in out, out

    # a frozen manifest whose range no longer exists cannot be replayed either
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest.append({"number": 3, "title": "pr 3", "base": "0" * 40, "head": "1" * 40})
    (tmp_path / "frozen.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert replay.main(["--manifest", str(tmp_path / "frozen.json"), "--out", str(out_dir)]) == 1
    out = capsys.readouterr().out
    assert "1 of 1 measured PRs had at least one blocking finding" in out, out
    assert "2 of 3 PRs could not be measured: #2, #3" in out, out


# --- a blob's line endings never move a hit, its scope or its waiver ---


def _windows_write_text(self, data, encoding=None, errors=None, newline=None):
    """``Path.write_text`` as on Windows, where ``newline=None`` turns each "\n" into "\r\n"."""
    if newline is None:
        data = data.replace("\n", "\r\n")
    with open(self, "w", encoding=encoding, errors=errors, newline="") as fh:
        return fh.write(data)


def test_crlf_blob_measures_like_lf(tmp_path, monkeypatch):
    waived = _SWALLOW.replace("except Exception:", "except Exception:  # health: allow BLE001 S110 -- boundary")
    results = {}
    for name, eol in (("lf", "\n"), ("crlf", "\r\n")):
        repo, base = _repo(tmp_path / name)
        _git(repo, "config", "core.autocrlf", "false")
        (repo / "pkg/b.py").write_bytes(waived.replace("\n", eol).encode("utf-8"))
        head = _commit(repo, {})
        assert (eol == "\r\n") == (b"\r\n" in subprocess.run(
            ["git", "show", f"{head}:pkg/b.py"], cwd=repo, capture_output=True, timeout=60, check=True).stdout)
        with monkeypatch.context() as patch:
            patch.setattr(Path, "write_text", _windows_write_text)
            measurer = Measurer(repo, resolve_ruff(repo), known_env=set(), first_party=frozenset())
            base_m, head_m = measurer.measure(base, []), measurer.measure(head, ["pkg/b.py"])
        findings = compare(base_m, head_m, gitio.changed_files(repo, base, head))
        apply_allows(findings, head_m)
        results[name] = sorted((f.rule, f.scope, f.line, f.allowed_reason) for f in findings)
    assert results["lf"] == [("BLE001", "other", 4, "boundary"), ("S110", "other", 4, "boundary")]
    assert results["crlf"] == results["lf"]


def test_read_files_batch_matches_read_file_across_bom_missing_and_dirs(tmp_path):
    repo, _ = _repo(tmp_path)
    rev = _commit(repo, {
        "pkg/plain.py": "x = 1\n",
        "pkg/bom.py": "\ufeffy = 2\n",
        "pkg/sub/nested.py": "z = 3\n",
    })
    paths = ["pkg/plain.py", "pkg/bom.py", "pkg/missing.py", "pkg/sub", "pkg/sub/nested.py", "pkg/plain.py"]
    for tree in (rev, None):
        batched = gitio.read_files(repo, tree, paths)
        expected = {
            p: text for p in dict.fromkeys(paths)
            if (text := gitio.read_file(repo, tree, p)) is not None
        }
        # `git show rev:pkg/sub` prints a tree listing whereas `read_files` skips non-blobs like disk reads.
        expected.pop("pkg/sub", None)
        assert batched == expected


def test_changed_files_defers_base_tree_listing_without_move_candidates(tmp_path, monkeypatch):
    repo, base = _repo(tmp_path)
    _commit(repo, {"hermes_agent/compat/moves.py": 'MOVES: dict[str, str] = {"tools.x": "pkg.x"}\n'})
    head = _commit(repo, {"pkg/a.py": _LEGACY + "\n\n" + _SWALLOW + "\nX = 1\n"})
    monkeypatch.setattr(gitio, "tracked_files", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should stay lazy")))
    assert any(c.new == "pkg/a.py" for c in gitio.changed_files(repo, base, head))


def test_executable_lines_handles_multibyte_and_crlf():
    # Two string statements on one CRLF line where the first contains multibyte UTF-8 characters.
    src = "'日本語 os.environ.copy()'; 'os.environ.copy()'\r\nx = os.environ.copy()  # comment\r\n"
    _, spans = _scan_python_comments(src)
    lines = _executable_lines(src, ast.parse(src), spans)
    assert "os.environ.copy" not in lines[0]
    assert "os.environ.copy()" in lines[1] and "comment" not in lines[1]


def test_module_renames_trie_handles_overlapping_prefixes():
    renamed = module_renames({
        "tools.approval": "approval.gate",
        "tools.approval_context": "approval.context",
        "tools.environments": "terminal_backends",
        "tools.environments.base": "terminal_backends.environment",
    })
    assert renamed("import approval.gate") == "import tools.approval"
    assert renamed("import approval.context") == "import tools.approval_context"
    assert renamed("path = 'terminal_backends/environment.py'") == "path = 'tools/environments/base.py'"
    assert renamed("path = 'terminal_backends/x.py'") == "path = 'tools/environments/x.py'"


def test_measure_pair_matches_serial_measure_and_active_rule_filter(tmp_path):
    repo, base = _repo(tmp_path)
    head = _commit(repo, {
        "pkg/a.py": _LEGACY + "\n\n" + _SWALLOW + "\n\ndef added():\n    return 1\n",
        "pkg/b.py": "import subprocess\n\n\ndef run(cmd):\n    try:\n        return subprocess.run(cmd)\n    except Exception:\n        pass\n",
    })
    measurer = Measurer(repo, resolve_ruff(repo), known_env=set(), first_party=frozenset())
    changes = gitio.changed_files(repo, base, head)
    base_paths = sorted({c.old for c in changes if c.old})
    head_paths = sorted({c.new for c in changes if c.new})
    head_rules = {r.id for r in RULES if any(rule_applies(r, p) for p in head_paths)}

    s_base = measurer._measure(base, base_paths, _base_applies(None))
    s_head = measurer.measure(head, head_paths)
    p_base, p_head = measurer.measure_pair(base, base_paths, head, head_paths, active_rules=head_rules)

    assert compare(p_base, p_head, changes) == compare(s_base, s_head, changes)
    assert set(p_head["pkg/a.py"].units) == set(s_head["pkg/a.py"].units)
    assert list(p_head["pkg/b.py"].hits.items()) == list(s_head["pkg/b.py"].hits.items())


def test_parallel_ruff_chunks_and_ts_shards_match_single_batch(tmp_path, monkeypatch):
    repo, _ = _repo(tmp_path)
    py_files = {f"pkg/m{i}.py": f"def f{i}(x):\n    try:\n        return x + {i}\n    except Exception:\n        pass\n"
                for i in range(5)}
    _commit(repo, py_files)
    ruff = resolve_ruff(repo)
    paths = sorted(py_files)
    single = ruff_runner.run_ruff(ruff, repo, paths)
    monkeypatch.setattr(ruff_runner, "_CHUNK", 2)
    chunked = ruff_runner.run_ruff(ruff, repo, paths)
    assert chunked == single

    if shutil.which("node") is not None:
        manifest = {"devDependencies": {"typescript": ts_measure.pinned_typescript(REPO)}}
        ts_files = {f"web/m{i}.ts": f"export function f{i}(x: number): number {{\n  return x > {i} ? x : 0\n}}\n"
                    for i in range(4)}
        _commit(repo, {**ts_files, "package.json": json.dumps(manifest)})
        ts_paths = sorted(ts_files)
        single_ts = ts_measure.measure_ts(repo, repo, ts_paths)
        monkeypatch.setattr(ts_measure, "_SHARD_MIN_BYTES", 1)
        monkeypatch.setattr(ts_measure, "_SHARD_TARGET_BYTES", 1)
        sharded_ts = ts_measure.measure_ts(repo, repo, ts_paths)
        assert sharded_ts == single_ts


@pytest.mark.platforms("linux")
def test_fork_parallel_measure_pair_matches_serial_in_clean_process(tmp_path):
    repo, base = _repo(tmp_path)
    # 24 head files >= _FORK_MIN_PY exercises `_run_forked` in a single-threaded child process.
    files = {f"pkg/f{i}.py": f"def fn{i}(x):\n    return x + {i}\n" for i in range(23)}
    files["pkg/bad.py"] = _SWALLOW.replace("other", "fresh")
    head = _commit(repo, files)
    script = (
        f"import json, sys; sys.path.insert(0, {str(REPO)!r}); "
        "from pathlib import Path; "
        "from scripts.code_health import gitio, measure, ruff_runner; "
        "from scripts.code_health.compare import compare; "
        f"repo = Path({str(repo)!r}); base, head = {base!r}, {head!r}; "
        "changes = gitio.changed_files(repo, base, head); "
        "bp = sorted({c.old for c in changes if c.old}); "
        "hp = sorted({c.new for c in changes if c.new}); "
        "assert measure._can_fork_parallel(len(hp) + len(bp)); "
        "m = measure.Measurer(repo, ruff_runner.resolve_ruff(repo), known_env=set(), first_party=frozenset()); "
        "fork_calls = []; orig_fork = m._run_forked; "
        "m._run_forked = lambda *a, **kw: (fork_calls.append(1), orig_fork(*a, **kw))[1]; "
        "pb, ph = m.measure_pair(base, bp, head, hp); "
        "assert len(fork_calls) == 1; "
        "measure._FORK_MIN_PY = 10_000; "
        "sb, sh = m.measure_pair(base, bp, head, hp); "
        "assert len(fork_calls) == 1; "
        "assert compare(pb, ph, changes) == compare(sb, sh, changes); "
        "assert sorted(p for p in ph if ph[p].lines) == hp; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0 and proc.stdout.strip() == "OK", proc.stdout + proc.stderr


def test_cli_basecache_reuses_complete_base_without_narrow_rule_poisoning(tmp_path, monkeypatch, capsys):
    # A narrow run (only tests/ on head, deleting a prod file on base) populates basecache; a later
    # run touching that same prod file must reuse the cached entry without missing production rules
    # (HX001) or bogus HX002 hits from an empty known_env set.
    repo, _ = _repo(tmp_path)
    base = _commit(repo, {
        "pkg/mod.py": (
            "import os\n\n"
            "def existing_env():\n    return os.getenv('HERMES_EXISTING')\n\n"
            "def old_home():\n    return os.path.expanduser('~/.hermes/data')\n"
        ),
        "tests/test_mod.py": "def test_ok():\n    assert True\n",
    })
    head_narrow = _commit(repo, {
        "pkg/mod.py": None,
        "tests/test_mod.py": "def test_ok():\n    assert 1 == 1\n",
    })
    _git(repo, "checkout", "-q", base)
    head_prod = _commit(repo, {
        "pkg/mod.py": (
            "import os\n\n"
            "def existing_env():\n    return os.getenv('HERMES_EXISTING')\n\n"
            "def old_home():\n    pass\n    return os.path.expanduser('~/.hermes/data')\n"
        ),
    })

    cache_root = tmp_path / "cache"
    monkeypatch.setenv("HERMES_CHECK_CACHE_DIR", str(cache_root))

    # Run 1 (cold): head only touches tests/ (neither HX001 nor HX002 applies to head_paths),
    # while base_paths includes pkg/mod.py.
    assert run(repo, base, head_narrow, as_json=True) == 0
    capsys.readouterr()

    # Verify the cached base entry for pkg/mod.py has HX001 (not filtered out) and no bogus HX002.
    fp = gitio.first_party_names(repo, base) | gitio.first_party_names(repo, head_prod)
    key = basecache.engine_digest(repo, sorted(fp))
    _, cached, missing = basecache.load_base(repo, base, ["pkg/mod.py"], key)
    assert missing == [] and "pkg/mod.py" in cached
    cached_rules = {h.rule for h in cached["pkg/mod.py"].hits}
    assert "HX001" in cached_rules and "HX002" not in cached_rules

    # Run 2 (warm): reuses cached pkg/mod.py (no measure_pair call) and produces zero findings.
    pair_calls: list[int] = []
    orig_pair = Measurer.measure_pair
    monkeypatch.setattr(
        Measurer, "measure_pair",
        lambda self, *a, **kw: (pair_calls.append(1), orig_pair(self, *a, **kw))[1],
    )
    assert run(repo, base, head_prod, as_json=True) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert pair_calls == []


def test_kgram_matching_blocks_matches_difflib_sequence_matcher():
    def expand(blocks):
        return sorted((i + k, j + k) for i, j, size in blocks for k in range(size))

    # Tricky repeated-line tie-breaking + randomized edits.
    cases = [
        (["C", "A"], ["A", "A"]),
        (["", "pass", "", "pass", "x"], ["pass", "", "pass", ""]),
    ]
    rng = random.Random(42)
    for _ in range(500):
        old = [rng.choice(("a", "b", "c", "d", "", "pass")) for _ in range(rng.randrange(50))]
        new = old[:]
        for _ in range(rng.randrange(6)):
            pos = rng.randrange(len(new) + 1)
            new[pos : pos + rng.randrange(6)] = [
                rng.choice(("a", "b", "c", "d", "", "pass")) for _ in range(rng.randrange(6))
            ]
        cases.append((old, new))

    for old, new in cases:
        ref = expand(SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks())
        assert expand(_matching_blocks_for_hits(old, new)) == ref
        # Hit-range pruning must preserve kept/survived membership for every hit index.
        if old and new:
            old_hits = sorted({rng.randrange(len(old)) for _ in range(max(1, len(old) // 5))})
            new_hits = sorted({rng.randrange(len(new)) for _ in range(max(1, len(new) // 5))})
            pruned = _matching_blocks_for_hits(old, new, old_hits, new_hits)
            ref_old = {i for i, _ in ref}
            ref_new = {j for _, j in ref}
            pruned_old = {i + k for i, _, s in pruned for k in range(s)}
            pruned_new = {j + k for _, j, s in pruned for k in range(s)}
            assert {h for h in old_hits if h in pruned_old} == {h for h in old_hits if h in ref_old}
            assert {h for h in new_hits if h in pruned_new} == {h for h in new_hits if h in ref_new}


def test_first_party_names_matches_full_tree_for_rev_and_worktree(tmp_path):
    repo, _ = _repo(tmp_path)
    rev = _commit(repo, {
        "root_mod.py": "x = 1\n",
        "pkg_a/__init__.py": "",
        "pkg_a/sub/__init__.py": "",
        "pkg_a/sub/leaf.py": "y = 2\n",
        "no_init/mod.py": "z = 3\n",
        "README.md": "hi\n",
    })
    for tree in (rev, None):
        assert gitio.first_party_names(repo, tree) == frozenset({"root_mod", "pkg_a"})


def test_ts_file_tokens_handles_jsx_regex_templates_and_jsdoc(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node not available")
    repo, _ = _repo(tmp_path)
    manifest = {"devDependencies": {"typescript": ts_measure.pinned_typescript(REPO)}}
    base_tsx = (
        "/** JSDoc comment */\n"
        "export function View(x: string) {\n"
        "  const re = /foo\\/bar/gi;\n"
        "  const tpl = `a ${x} b`;\n"
        "  if (re.test(tpl)) {}\n"
        "  return <div>  hello   {x}  </div>;\n"
        "}\n"
    )
    comment_edited = (
        "/** Different JSDoc */\n"
        "export function View(x: string) {\n"
        "  // inline comment\n"
        "  const re = /foo\\/bar/gi;\n"
        "  const tpl = `a ${x} b`;\n"
        "  if (re.test(tpl)) {}\n"
        "  return <div>  hello   {x}  </div>;\n"
        "}\n"
    )
    _commit(repo, {
        "package.json": json.dumps(manifest),
        "web/a.tsx": base_tsx,
        "web/b.tsx": comment_edited,
    })
    out = ts_measure.measure_ts(repo, repo, ["web/a.tsx", "web/b.tsx"])
    assert out["web/a.tsx"]["units"][0]["hash"] == out["web/b.tsx"]["units"][0]["hash"]


@pytest.mark.platforms("linux")
def test_fork_worker_death_fails_cleanly_without_hanging(tmp_path):
    repo, _ = _repo(tmp_path)
    script = (
        f"import os, signal, subprocess, sys\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "from pathlib import Path\n"
        "from scripts.code_health import measure\n"
        f"repo = Path({str(repo)!r})\n"
        "m = measure.Measurer(repo, [], known_env=set(), first_party=frozenset())\n"
        "orig = measure._fork_py_worker\n"
        "def dying_worker(idx):\n"
        "    if idx == 0:\n"
        "        os.kill(os.getpid(), signal.SIGKILL)\n"
        "    return orig(idx)\n"
        "measure._fork_py_worker = dying_worker\n"
        "py_tasks = [(0, f'pkg/f{i}.py', f'def fn{i}(x): return x + {i}\\n', lambda r, p: True) for i in range(24)]\n"
        "def ext(job):\n"
        "    subprocess.run([sys.executable, '-c', 'import time; time.sleep(0.2)'], capture_output=True, check=True)\n"
        "    return ('ruff', 0, {})\n"
        "try:\n"
        "    m._run_forked(py_tasks, [('ruff', 0, repo, [])], ext, {}, {})\n"
        "    sys.exit(9)\n"
        "except RuntimeError:\n"
        "    print('CLEAN_RUNTIME_ERROR')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True, timeout=15, check=False)
    assert proc.returncode == 0 and proc.stdout.strip() == "CLEAN_RUNTIME_ERROR", proc.stdout + proc.stderr


@pytest.mark.platforms("linux")
def test_fork_worker_timeout_terminates_wedged_workers_promptly(tmp_path):
    repo, _ = _repo(tmp_path)
    script = (
        f"import sys, time\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "from pathlib import Path\n"
        "from scripts.code_health import measure\n"
        f"repo = Path({str(repo)!r})\n"
        "m = measure.Measurer(repo, [], known_env=set(), first_party=frozenset())\n"
        "measure._FORK_TIMEOUT_S = 0.5\n"
        "def slow_worker(idx):\n"
        "    time.sleep(30)\n"
        "measure._fork_py_worker = slow_worker\n"
        "py_tasks = [(0, f'pkg/f{i}.py', f'def fn{i}(x): return x + {i}\\n', lambda r, p: True) for i in range(24)]\n"
        "t0 = time.monotonic()\n"
        "try:\n"
        "    m._run_forked(py_tasks, [], lambda job: ('ruff', 0, {}), {}, {})\n"
        "    sys.exit(9)\n"
        "except RuntimeError as exc:\n"
        "    dt = time.monotonic() - t0\n"
        "    assert 'timed out' in str(exc) and dt < 5.0, (exc, dt)\n"
        "    print('CLEAN_TIMEOUT')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True, timeout=15, check=False)
    assert proc.returncode == 0 and proc.stdout.strip() == "CLEAN_TIMEOUT", proc.stdout + proc.stderr
