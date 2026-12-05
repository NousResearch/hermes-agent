"""Shared temporary-repo and fake-linter helpers for lint_baseline tests."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    return env


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        stdin=subprocess.DEVNULL,
        timeout=60,
        check=True,
    )
    return proc.stdout.strip()


def _make_fake_tools(tmp_path: Path) -> tuple[str, str]:
    """Deterministic fake ruff and ty binaries that flag explicit marker tokens."""
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    ruff_bin = bin_dir / "fake-ruff.py"
    ty_bin = bin_dir / "fake-ty.py"
    ruff_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('ruff 0.15.13')\n"
        "    sys.exit(0)\n"
        "files = args[args.index('--') + 1:] if '--' in args else [str(p) for p in pathlib.Path('.').rglob('*.py')]\n"
        "out = []\n"
        "for rel in files:\n"
        "    p = pathlib.Path(rel)\n"
        "    if not p.is_file(): continue\n"
        "    for i, line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(), 1):\n"
        "        if 'PLANTED_RUFF' in line:\n"
        "            out.append({'code': 'F841', 'filename': str(p.resolve()), 'location': {'row': i}, 'message': line.split('=')[0].strip()})\n"
        "print(json.dumps(out))\n",
        encoding="utf-8",
    )
    ty_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('ty 1.1.0')\n"
        "    sys.exit(0)\n"
        "files = args[args.index('--') + 1:] if '--' in args else [str(p) for p in pathlib.Path('.').rglob('*.py')]\n"
        "out = []\n"
        "for rel in files:\n"
        "    p = pathlib.Path(rel)\n"
        "    if not p.is_file(): continue\n"
        "    for i, line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(), 1):\n"
        "        if 'PLANTED_TY_WARN' in line:\n"
        "            out.append({'check_name': 'deprecated', 'severity': 'minor', 'location': {'path': p.as_posix(), 'positions': {'begin': {'line': i}}}, 'description': line.split('=')[0].strip()})\n"
        "        elif 'PLANTED_TY_IMPORT' in line:\n"
        "            out.append({'check_name': 'import-not-found', 'severity': 'major', 'location': {'path': p.as_posix(), 'positions': {'begin': {'line': i}}}, 'description': line.split('=')[0].strip()})\n"
        "        elif 'PLANTED_TY' in line:\n"
        "            out.append({'check_name': 'invalid-assignment', 'severity': 'major', 'location': {'path': p.as_posix(), 'positions': {'begin': {'line': i}}}, 'description': line.split('=')[0].strip()})\n"
        "print(json.dumps(out))\n",
        encoding="utf-8",
    )
    ruff_bin.chmod(0o755)
    ty_bin.chmod(0o755)
    if sys.platform == "win32":
        ruff_cmd = bin_dir / "fake-ruff.cmd"
        ty_cmd = bin_dir / "fake-ty.cmd"
        ruff_cmd.write_text(f'@"{sys.executable}" "{ruff_bin}" %*\r\n', encoding="utf-8")
        ty_cmd.write_text(f'@"{sys.executable}" "{ty_bin}" %*\r\n', encoding="utf-8")
        return str(ruff_cmd), str(ty_cmd)
    return str(ruff_bin), str(ty_bin)


def _init_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    shutil.copy2(REPO / "pyproject.toml", repo / "pyproject.toml")
    shutil.copy2(REPO / "ruff.toml", repo / "ruff.toml")
    (repo / "scripts").mkdir()
    shutil.copy2(REPO / "scripts/lint_diff.py", repo / "scripts/lint_diff.py")
    (repo / "pkg").mkdir()
    (repo / "pkg/existing.py").write_text("X = 1  # PLANTED_RUFF PLANTED_TY\n", encoding="utf-8")
    (repo / "pkg/mod.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def _make_failing_tool(tmp_path: Path, name: str, body: str) -> str:
    tool = tmp_path / f"{name}.py"
    tool.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    tool.chmod(0o755)
    if sys.platform == "win32":
        cmd = tmp_path / f"{name}.cmd"
        cmd.write_text(f'@"{sys.executable}" "{tool}" %*\r\n', encoding="utf-8")
        return str(cmd)
    return str(tool)
