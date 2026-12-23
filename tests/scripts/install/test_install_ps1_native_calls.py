"""install.ps1 native calls survive Windows PowerShell 5.1, and reruns keep local work.

Windows PowerShell 5.1 turns a native command's redirected stderr into an
ErrorRecord that terminates a script running under
``$ErrorActionPreference = "Stop"``. These run the real installer under
``powershell.exe`` (5.1) -- dot-sourced for its helpers, or as the real
``-Stage repository -Json`` entry against local git repositories.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.platforms("windows")
INSTALLER = Path(__file__).resolve().parents[3] / "scripts" / "install.ps1"


def _powershell() -> str:
    powershell = shutil.which("powershell")
    assert powershell, "Windows PowerShell 5.1 is part of every supported Windows"
    return powershell


def _dot_sourced(body: str) -> subprocess.CompletedProcess:
    script = f'$ErrorActionPreference = "Stop"; . "{INSTALLER}"; {body}'
    return subprocess.run([_powershell(), "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
                          capture_output=True, text=True, timeout=120, check=False)


def test_native_stderr_under_stop_leaves_the_exit_code_to_the_caller():
    result = _dot_sourced('Invoke-Native { cmd /c "echo soft-failure 1>&2 & exit 3" 2>$null }; '
                          '"exit=$LASTEXITCODE preference=$ErrorActionPreference"')
    assert result.returncode == 0, result.stdout + result.stderr
    assert "exit=3 preference=Stop" in result.stdout


def test_repository_url_reaches_git_but_not_stage_messages(tmp_path, monkeypatch):
    url = "https://example.invalid/private-source.git"
    monkeypatch.setenv("HERMES_REPO_URL", url)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    result = _dot_sourced(r'''
        function Ensure-Git { $true }
        function Test-QuietOutput { $false }
        function git {
            $global:LASTEXITCODE = 0
            if ($args[0] -eq 'clone' -and $args[-2] -eq $env:HERMES_REPO_URL) {
                New-Item -ItemType Directory -Path (Join-Path $args[-1] '.git') -Force | Out-Null
            }
            if ($args -contains 'set-url' -and $args[-1] -eq $env:HERMES_REPO_URL) {
                $global:LASTEXITCODE = 3
            }
        }
        $Channel = 'main'
        Stage-Repository
        try { Stage-Repository } catch { Write-Host "$script:FailureClass $_" }
    ''')
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert url not in output
    assert "Cloning repository (main) into" in output
    assert "git_fetch_failed cannot update origin URL" in output


def test_stable_direct_clone_failure_does_not_repeat_no_checkout_clone(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    result = _dot_sourced(r'''
        function Ensure-Git { $true }
        function Test-QuietOutput { $false }
        function Get-StableTarget { "v1.2.3" }
        function git {
            if ($args[0] -eq "clone") { $global:cloneCalls += 1 }
            $global:LASTEXITCODE = 1
        }
        $global:cloneCalls = 0
        $Channel = "stable"
        try { Stage-Repository } catch { Write-Host "$script:FailureClass $_" }
        Write-Host "clone_calls=$global:cloneCalls"
    ''')
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "git_clone_failed" in output
    assert "clone_calls=3" in output


@pytest.mark.parametrize("existing", [False, True])
def test_relative_quiet_log_follows_powershell_location(tmp_path, monkeypatch, existing):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_HOME", "relative-home")
    relative = Path("relative-home/logs/install.log")
    other = tmp_path / relative
    other.parent.mkdir(parents=True)
    log = tmp_path / "checkout" / relative
    log.parent.mkdir(parents=True)
    if existing:
        other.write_bytes(b"untouched")
        log.write_bytes(b"earlier\n")
    result = _dot_sourced(r'''
        function Test-QuietOutput { $true }
        Push-Location checkout
        Invoke-Logged 'step' { cmd /c echo child-output }
    ''')
    assert result.returncode == 0, result.stdout + result.stderr
    if existing:
        assert other.read_bytes() == b"untouched"
    else:
        assert not other.exists()
    assert "child-output" in log.read_text(encoding="utf-8")


def test_quiet_log_fallback_streams_and_preserves_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "logs" / "install.log").mkdir(parents=True)
    result = _dot_sourced(r'''
        function Test-QuietOutput { $true }
        Invoke-Logged 'step' { cmd /c "echo from-child & exit 3" }
        Write-Host "exit=$LASTEXITCODE"
    ''')
    assert result.returncode == 0, result.stdout + result.stderr
    assert "from-child" in result.stdout and "exit=3" in result.stdout


@pytest.mark.parametrize("existing", [False, True])
def test_quiet_log_is_private_before_child_output(tmp_path, monkeypatch, existing):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    log = tmp_path / "logs" / "install.log"
    if existing:
        log.parent.mkdir()
        log.write_bytes(b"earlier\n")
    result = _dot_sourced(r'''
        function Test-QuietOutput { $true }
        Invoke-Logged 'step' {
            $acl = Get-Acl -LiteralPath (Join-Path $HermesHome 'logs\install.log')
            $rules = $acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier])
            if ($acl.AreAccessRulesProtected -and $rules.Count -eq 1 -and
                $rules[0].IdentityReference -eq [System.Security.Principal.WindowsIdentity]::GetCurrent().User) {
                cmd /c echo private-output
            }
        }
    ''')
    assert result.returncode == 0, result.stdout + result.stderr
    text = log.read_text(encoding="utf-8")
    assert "private-output" in text
    assert not existing or text.startswith("earlier\n")


def test_path_uv_must_run_and_meet_the_pin(tmp_path):
    for name, body in {"old": "@echo uv 0.6.17", "new": "@echo uv 99.0.0 (abc 2099-01-01)",
                       "broken": "@echo boom 1>&2 & exit /b 1"}.items():
        (tmp_path / f"{name}.cmd").write_text(body + "\r\n")
    checks = "; ".join(f'"{n}=$(Test-UvAtLeastPin \'{tmp_path / (n + ".cmd")}\')"' for n in ("old", "new", "broken"))
    result = _dot_sourced(checks)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.split() == ["old=False", "new=True", "broken=False"]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def _ready_git(pinned_git_store, monkeypatch):
    """The repository-stage tests share one ready pinned Git (see conftest.py)."""
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(pinned_git_store))


def _stage(origin: Path, home: Path, *extra: str, **env_extra: str) -> tuple[subprocess.CompletedProcess, dict]:
    env = dict(os.environ, HERMES_REPO_URL=str(origin), HERMES_HOME=str(home), **env_extra)
    result = subprocess.run([_powershell(), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(INSTALLER),
                             "-Stage", "repository", "-Json", *extra],
                            env=env, capture_output=True, text=True, timeout=180, check=False)
    frames = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(frames) == 1, result.stdout + result.stderr
    return result, frames[0]


@pytest.mark.usefixtures("_ready_git")
def test_rerun_parks_local_work_and_pins_only_branch_commits(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    (origin / "README").write_text("one", encoding="utf-8")
    _git(origin, "add", "README")
    _git(origin, "commit", "-qm", "one")
    home = tmp_path / "home"
    install = home / "hermes-agent"
    assert _stage(origin, home)[1]["ok"] is True
    (install / "README").write_text("local edit", encoding="utf-8")
    (origin / "README").write_text("two", encoding="utf-8")
    _git(origin, "commit", "-qam", "two")
    _git(origin, "checkout", "-qb", "side")
    (origin / "README").write_text("side", encoding="utf-8")
    _git(origin, "commit", "-qam", "side")
    off_branch = _git(origin, "rev-parse", "HEAD")
    _git(origin, "checkout", "-q", "main")

    result, frame = _stage(origin, home)
    assert frame["ok"] is True, result.stdout + result.stderr
    assert (install / "README").read_text(encoding="utf-8-sig") == "two"
    assert "local edit" in _git(install, "stash", "show", "-p", "stash@{0}")

    result, frame = _stage(origin, home, "-Commit", off_branch)
    assert frame["ok"] is False
    assert "is not on branch main" in frame["reason"]


def _pin_fixture(tmp_path: Path) -> tuple[Path, str, str]:
    """main: pin <- tip; side: a commit off main."""
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    (origin / "README").write_text("one", encoding="utf-8")
    _git(origin, "add", "README")
    _git(origin, "commit", "-qm", "one")
    pin = _git(origin, "rev-parse", "HEAD")
    (origin / "README").write_text("tip", encoding="utf-8")
    _git(origin, "commit", "-qam", "tip")
    _git(origin, "config", "uploadpack.allowFilter", "true")
    _git(origin, "checkout", "-qb", "side")
    (origin / "README").write_text("side", encoding="utf-8")
    _git(origin, "commit", "-qam", "side")
    off_branch = _git(origin, "rev-parse", "HEAD")
    _git(origin, "checkout", "-q", "main")
    return origin, pin, off_branch


def _clone_argv(trace: Path) -> list[str]:
    [line] = [line for line in trace.read_text(encoding="utf-8-sig", errors="replace").splitlines() if "built-in: git clone " in line]
    return line.split("built-in: git clone ", 1)[1].split()


@pytest.mark.usefixtures("_ready_git")
def test_pinned_fresh_clone_never_materializes_the_branch_tip(tmp_path):
    """A pinned install (the desktop bootstrap passes -Commit) checks out only the pin, as install.sh does."""
    origin, pin, _ = _pin_fixture(tmp_path)
    for name, extra, readme, no_checkout in (("pinned", ("-Commit", pin), "one", True), ("tip", (), "tip", False)):
        home, trace = tmp_path / name, tmp_path / f"{name}.trace"
        result, frame = _stage(origin, home, *extra, GIT_TRACE=str(trace))
        assert frame["ok"] is True, result.stdout + result.stderr
        install = home / "hermes-agent"
        assert (install / "README").read_text(encoding="utf-8-sig") == readme
        assert _git(install, "status", "--porcelain") == ""
        assert ("--no-checkout" in _clone_argv(trace)) is no_checkout
    assert _git(tmp_path / "pinned" / "hermes-agent", "rev-parse", "HEAD") == pin


@pytest.mark.usefixtures("_ready_git")
def test_pinned_fresh_clone_publishes_nothing_when_the_pin_is_refused(tmp_path):
    origin, _, off_branch = _pin_fixture(tmp_path)
    home = tmp_path / "home"
    _, frame = _stage(origin, home, "-Commit", off_branch)
    assert frame["ok"] is False
    assert "is not on branch main" in frame["reason"]
    assert not (home / "hermes-agent").exists()
    assert not list(home.glob(".hermes-clone-*"))
