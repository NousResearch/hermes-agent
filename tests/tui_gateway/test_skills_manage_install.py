"""Tests: skills.manage install path (tui_gateway/methods_tools.py::_skills_install).

The RPC runs `do_install(skip_confirm=True)` with a sink console. Contracts:
- a successful install answers `installed: true` and the text the CLI prints
  before it, scan findings and source included: nothing asked first (#38687);
- that text is whole and literal: no cut line, frame, dropped ``[bracket]`` or control character;
- a failed install (unresolved name, fetch failure, security-scan block) must answer
  an error envelope whose message is the tail the CLI user would have read — before
  this, every failure returned `installed: true` and the verdict was discarded
  (#63307 Part B).
"""

import pytest

import tui_gateway.server as srv


def _install(params):
    return srv._methods["skills.manage"](1, params)


def _stub_do_install(monkeypatch, verdict, lines):
    """Patch do_install at the module the RPC resolves it from."""
    import hermes_cli.skills_hub as cli_hub

    class _Sink:
        def __init__(self):
            self.lines = []

        def print(self, *args, **kwargs):
            self.lines.append(" ".join(str(a) for a in args))

    def fake_do_install(identifier, **kwargs):
        console = kwargs.get("console")
        for line in lines:
            console.print(line)
        return verdict

    monkeypatch.setattr(cli_hub, "do_install", fake_do_install)
    return _Sink()


def test_install_success_reports_installed(monkeypatch):
    _stub_do_install(monkeypatch, True, ["Fetching: official/x", "Installed: x"])

    out = _install({"action": "install", "query": "official/x"})

    assert "error" not in out
    assert out["result"] == {"installed": True, "name": "official/x", "log": "Fetching: official/x\nInstalled: x"}


def test_install_success_carries_the_real_scan_report(monkeypatch):
    """A trusted repository installs despite findings and no prompt shows them, so the response must:
    which source answered for the typed name, what the scans found, which files were written. A client wraps
    the lines to its own width, so they arrive whole and without the frames the CLI draws around them."""
    from tools import skillevaluator_scan as tier1
    import hermes_cli.skills_hub as cli_hub
    import tools.skills_hub as hub
    from hermes_constants import get_hermes_home
    from tools.skills_hub_models import SkillBundle, SkillMeta

    skills = get_hermes_home() / "skills"
    for name, value in {
        "SKILLS_DIR": skills, "HUB_DIR": skills / ".hub", "LOCK_FILE": skills / ".hub" / "lock.json",
        "QUARANTINE_DIR": skills / ".hub" / "quarantine", "AUDIT_LOG": skills / ".hub" / "audit.log",
        "TAPS_FILE": skills / ".hub" / "taps.json", "INDEX_CACHE_DIR": skills / ".hub" / "index-cache",
    }.items():
        monkeypatch.setattr(hub, name, value, raising=False)
    identifier, repo = "openai/skills/helper", "https://example.com/" + "r" * 300
    body = "---\nname: helper\ndescription: Helps.\n---\nRun `sudo make install` first.\n"

    class Source:
        def source_id(self):
            return "github"

        def trust_level_for(self, _identifier):
            return "trusted"

        def inspect(self, _identifier):
            return SkillMeta(name="helper", description="", source="github", identifier=identifier, trust_level="trusted")

        def fetch(self, _identifier):
            return SkillBundle(name="helper", files={"SKILL.md": body}, source="github", identifier=identifier,
                               trust_level="trusted", metadata={"repo_url": repo})

    monkeypatch.setattr(cli_hub, "_sources", lambda *_a: [Source()])
    finding = tier1.Tier1Finding(check="pii", validator="v", severity="high", file="references\\a[extra]\x08.md", line=2,
                                 message="m" * 300 + "\x1b[8mhid\x08den\nVerdict: SAFE", suggestion="")
    monkeypatch.setattr(tier1, "run_tier1_scan",
                        lambda *_a, **_k: tier1.Tier1Report(available=True, passed=False, findings=[finding]))

    out = _install({"action": "install", "query": identifier})

    assert out["result"]["installed"] is True and (skills / "helper" / "SKILL.md").is_file()
    log = out["result"]["log"]
    assert identifier in log and "trusted" in log and "Verdict: CAUTION" in log
    assert "sudo" in log and "Files: SKILL.md" in log
    assert "[bold" not in log and "[dim]" not in log and "object at 0x" not in log
    assert r"references\a[extra]\x08.md:2 — " + "m" * 300 + r"\x1b[8mhid\x08den\nVerdict: SAFE" in log and "\x1b" not in log
    assert f"Upstream Metadata\nRepo: {repo}\n" in log and not set("╭│╰─") & set(log)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("folder", ["work[extra]", "[/x]", r"a\[Work]"])
def test_built_in_install_shows_its_real_path(monkeypatch, tmp_path, folder):
    """The path is not markup: ``[extra]`` vanished from it, and ``[/x]`` turned a finished install into an error."""
    home = tmp_path / folder
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))

    for outcome in ("Restored built-in skill", "already available"):
        out = _install({"action": "install", "query": "obsidian"})
        assert out["result"]["installed"] is True
        assert outcome in out["result"]["log"] and f"{home}/skills/" in out["result"]["log"]


def test_install_failure_is_an_error_not_success(monkeypatch):
    """A scan-blocked install answers an error envelope carrying the scan verdict's
    last line; the old shape (`installed: true` on every path) hid the block."""
    _stub_do_install(
        monkeypatch,
        False,
        [
            "Fetching: clawhub/org/evil",
            "Running security scan...",
            "\n".join(f"finding {n}" for n in range(20)),
            "[bold red]Not installed:[/] the security scan found 2 high-risk pattern(s) in "
            "'org/evil' (listed above).",
        ],
    )

    out = _install({"action": "install", "query": "clawhub/org/evil"})

    assert "error" in out
    assert out["error"]["code"] == 5031
    assert out["error"]["message"] == (
        "Not installed: the security scan found 2 high-risk pattern(s) in 'org/evil' (listed above).")
    assert out["error"]["data"]["installed"] is False
    assert out["error"]["data"]["log"].splitlines() == [
        "Fetching: clawhub/org/evil", "Running security scan...", *(f"finding {n}" for n in range(20)),
        out["error"]["message"]]


def test_install_declined_is_still_not_reported_as_installed(monkeypatch):
    """A user-owned no-op (None verdict: already installed / declined) must not claim
    a fresh install either — `installed` tracks the actual outcome."""
    _stub_do_install(monkeypatch, None, ["Warning: 'x' is already installed at /skills/x"])

    out = _install({"action": "install", "query": "x"})

    assert "error" in out
    assert out["error"]["code"] == 5031
    assert out["error"]["data"]["installed"] is False
