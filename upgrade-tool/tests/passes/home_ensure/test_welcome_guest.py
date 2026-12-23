"""welcome-guest on hand-built installations. Expectations from the tagged bootstrap:

v0.22.0 hermes_cli/free_tier_bootstrap.py:188-221, hermes_cli/welcome_trial.py:115-168,
hermes_cli/anon_auth.py:995-1023, hermes_cli/auth.py:735-809, hermes_cli/auth_nous.py:433-498
(identical at v0.22.2 and v0.22.4); v0.22.1 hermes_cli/anon_challenge.py:119-127 (the gateway is
not the local Desktop backend); v0.22.5 hermes_cli/free_tier_bootstrap.py:215-229 (local latch).
Token fields carry obvious placeholders, never token-shaped values.
"""

import json
import sqlite3
import stat
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pytest
from home_common import apply, crash_after_intent, machine

from hermes_upgrade import RELEASES

PASS = "welcome-guest"
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
GUEST = {"auth_method": "anonymous", "anon_token": "placeholder-guest", "account_tier": "anonymous",
         "user_id": "u1", "portal_base_url": "https://api.nousresearch.com"}
OWNER = "Earlier guest eligibility could not be confirmed. Check the original Desktop account."


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def home(path: Path, guest: dict | None = None, chats: int = 0) -> Path:
    path.mkdir(parents=True)
    (path / "config.yaml").write_text("model: x\n")
    if guest is not None:
        (path / "auth.json").write_text(json.dumps({"version": 1, "providers": {"nous": guest},
                                                    "active_provider": "nous"}, indent=2))
        (path / "auth.json").chmod(0o600)
    if chats:
        with closing(sqlite3.connect(path / "state.db")) as db:
            db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, model TEXT)")
            db.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT)")
            db.execute("INSERT INTO sessions VALUES ('s1', 'nous/welcome')")
            db.executemany("INSERT INTO messages (session_id) VALUES ('s1')", [()] * chats)
            db.commit()
    return path


def m(**changes):
    return machine(now=lambda: NOW, **changes)


def nous(path: Path) -> dict:
    return json.loads((path / "auth.json").read_text())["providers"]["nous"]


@pytest.mark.parametrize("target", ["0.22.0", "0.22.2"])
@pytest.mark.parametrize("shared", ["absent", "normal", "directory"])
def test_coupled_stamp_withheld(tmp_path, target, shared):
    root = home(tmp_path / "home", GUEST, chats=1)
    before = (root / "auth.json").read_bytes()
    mirror = root / "shared/nous_auth.json"
    if shared != "absent":
        mirror.parent.mkdir()
        mirror.parent.chmod(0o755)
        if shared == "directory":
            mirror.mkdir()
        else:
            mirror.write_text(json.dumps(GUEST))
    _, owed = apply(root, target, PASS, m(), owed_ok=True)
    assert (root / "auth.json").read_bytes() == before
    assert [o.kind for o in owed] == ["external"] and "H12" in owed[0].message
    if shared == "absent":
        assert not mirror.parent.exists()
    else:
        assert mode(mirror.parent) == 0o755
        assert mirror.is_dir() if shared == "directory" else mirror.read_text() == json.dumps(GUEST)


@pytest.mark.parametrize("target", ["0.22.1", "0.22.3", "0.22.4", "0.22.5", "1.0.2"])
def test_later_desktop_starts_do_not_grandfather(tmp_path, target):
    root = home(tmp_path / "home", GUEST, chats=1)
    before = (root / "auth.json").read_bytes()
    assert apply(root, target, PASS, m())[0] == [True]
    assert (root / "auth.json").read_bytes() == before and not (root / "shared").exists()


@pytest.mark.parametrize("change", [
    {"welcome_claim": False},  # a connector guest carries the key
    {"auth_method": "oauth"},  # not a guest
])
def test_only_a_keyless_guest_qualifies(tmp_path, change):
    root = home(tmp_path / "home", {**GUEST, **change}, chats=1)
    assert apply(root, "0.22.0", PASS, m())[0] == [True]


def test_no_free_model_conversation_no_claim(tmp_path):
    root = home(tmp_path / "home", GUEST)
    assert apply(root, "0.22.0", PASS, m())[0] == [True]


def test_another_identity_in_the_shared_store_blocks(tmp_path):
    root = home(tmp_path / "home", GUEST, chats=1)
    (root / "shared").mkdir()
    (root / "shared/nous_auth.json").write_text(json.dumps(
        {"access_token": "placeholder-a", "refresh_token": "placeholder-r"}))
    assert apply(root, "0.22.0", PASS, m())[0] == [True]


def test_profile_falls_back_to_the_root_guest_and_agrees(tmp_path):
    # Without a sticky choice the launch home is root or the profile; the profile has no Nous state,
    # so both read the root's guest, and the root chatted: one determinate but withheld stamp.
    root = home(tmp_path / "home", GUEST, chats=1)
    home(root / "profiles/work")
    _, owed = apply(root, "0.22.0", PASS, m(), owed_ok=True)
    assert "welcome_claim" not in nous(root) and not (root / "profiles/work/auth.json").exists()
    assert [o.kind for o in owed] == ["external"]


def test_disagreeing_launch_homes_raise_the_owner_notice(tmp_path):
    root = home(tmp_path / "home", GUEST)
    work = home(root / "profiles/work", {**GUEST, "anon_token": "placeholder-other"}, chats=1)
    before = (root / "auth.json").read_bytes(), (work / "auth.json").read_bytes()
    _, owed = apply(root, "0.22.0", PASS, m(), owed_ok=True)
    assert [(o.home, o.message) for o in owed] == [("root", OWNER)]
    assert ((root / "auth.json").read_bytes(), (work / "auth.json").read_bytes()) == before


@pytest.mark.parametrize("selection", [None, "default", "work"])
def test_desktop_selection_not_cli_sticky(tmp_path, selection):
    root = home(tmp_path / "home", GUEST)
    work = home(root / "profiles/work", {**GUEST, "anon_token": "placeholder-other"}, chats=1)
    (root / "active_profile").write_text("work\n")
    facts = m() if selection is None else m(desktop_launch_profile=selection)
    _, owed = apply(root, "0.22.0", PASS, facts, owed_ok=True)
    if selection is None:
        assert [o.message for o in owed] == [OWNER]
    else:
        assert [o.kind for o in owed] == (["external"] if selection == "work" else [])
    assert "welcome_claim" not in nous(work) and "welcome_claim" not in nous(root)
    assert not (root / "shared").exists()


@pytest.mark.parametrize("case", ["redirected", "corrupt"])
def test_undecided_inputs_are_reported_not_guessed(tmp_path, case):
    root = home(tmp_path / "home", GUEST, chats=1)
    env = {"HERMES_SHARED_AUTH_DIR": "/elsewhere"} if case == "redirected" else {}
    if case == "corrupt":
        (root / "auth.json").write_text("{not json")
    before = (root / "auth.json").read_bytes()
    _, owed = apply(root, "0.22.0", PASS, m(env=env), owed_ok=True)
    assert (root / "auth.json").read_bytes() == before and not (root / "shared").exists()
    assert [o.kind for o in owed] == ["damaged"] and "H13" in owed[0].message


@pytest.mark.parametrize("target", RELEASES[RELEASES.index("0.22.0"):])
def test_first_install_by_desktop_start(tmp_path, target):
    root = home(tmp_path / "home")
    config = root / "config.yaml"
    original = "# keep me\nmodel: x\nonboarding:\n  other: 42  # keep too\n"
    config.write_text(original)
    _, owed = apply(root, target, PASS, m(), owed_ok=True)
    if target in ("0.22.1", "0.22.3", "0.22.4"):
        assert not owed and config.read_text() == original
        return
    after = config.read_text()
    assert after == original + "  run: true\n"
    assert [o.kind for o in owed] == ["external"] and "reservation" in owed[0].message
    assert apply(root, target, PASS, m())[0] == [True]
    assert config.read_text() == after


@pytest.mark.parametrize("case", ["messages", "profile", "true", "false", "provider", "managed",
                                  "manual", "shared", "key", "oversize", "broken"])
def test_not_fresh_or_explicit(tmp_path, case):
    root = home(tmp_path / "home", chats=int(case == "messages"))
    config = root / "config.yaml"
    facts = m()
    if case == "profile":
        home(root / "profiles/work")
    elif case in ("true", "false"):
        config.write_text(f"onboarding:\n  run: {case}\n")
    elif case == "provider":
        config.write_text("model: {provider: custom}\n")
    elif case == "managed":
        facts = m(managed_file=lambda name: b"onboarding: {run: false}" if name == "config.yaml" else None)
    elif case == "manual":
        (root / "auth.json").write_text(json.dumps({"credential_pool": {"demo": [{"source": "manual:x"}]}}))
    elif case == "shared":
        (root / "nous_auth.json").write_text(json.dumps({"auth_method": "oauth"}))
    elif case == "key":
        (root / ".env").write_text("export OPENROUTER_API_KEY='fixture value'\n")
    elif case == "oversize":
        (root / ".env").write_bytes(b" " * (2**20 + 1))
    elif case == "broken":
        (root / "nous_auth.json").write_text("{")
    before = config.read_bytes()
    assert apply(root, "0.22.0", PASS, facts)[0] == [True]
    assert config.read_bytes() == before


@pytest.mark.parametrize("target", ["0.22.0", "1.0.2"])
def test_first_config_ignores_seeded_pool_and_deployment_key(tmp_path, target):
    root = home(tmp_path / "home")
    (root / "config.yaml").unlink()
    (root / "auth.json").write_text(json.dumps({"credential_pool": {"demo": [{"source": "env"}]}}))
    (root / ".env").write_text("HERMES_ANON_API_SECRET=fixture value\nGOOGLE_API_KEY=x\nGOOGLE_API_KEY=''\n")
    apply(root, target, PASS, m(), owed_ok=True)
    data = (root / "config.yaml").read_text()
    assert "run: true" in data
    assert ("_config_version: 57" in data) == (target == "1.0.2")


@pytest.mark.parametrize(("target", "key", "used"), [
    ("0.22.5", "CAMOFOX_URL", True), ("0.22.6", "CAMOFOX_URL", False),
    ("0.22.7", "AIRTABLE_API_KEY", True), ("0.23.0", "AIRTABLE_API_KEY", False),
    ("0.23.5", "QQ_APP_ID", True), ("0.23.6", "QQ_APP_ID", False),
    ("0.22.0", "KIMI_CODING_API_KEY", True), ("1.0.2", "FIXTURE_SETTING", True),
])
def test_user_keys_by_release(tmp_path, target, key, used):
    root = home(tmp_path / "home")
    manifest = root / "plugins/platforms/example/plugin.yaml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("optional_env: [FIXTURE_SETTING]\n")
    (root / ".env").write_text(f"{key}=fixture value\n")
    _, owed = apply(root, target, PASS, m(), owed_ok=True)
    assert bool(owed) is not used
    assert ("run: true" in (root / "config.yaml").read_text()) is not used


@pytest.mark.parametrize("target", ["0.22.0", "0.22.5", "1.0.2"])
@pytest.mark.parametrize("text", ["agent: 1\n", "agent: [x]\nmax_turns: 3\n", "agent: nope\n"])
def test_first_install_reads_onboarding_without_defaults(tmp_path, target, text):
    # HI-11: the tag reads `onboarding.run` with the no-defaults reader (v0.22.0
    # hermes_cli/onboarding_run.py:32-50 -> config_effective.py:33-36,52-56): an unrelated section
    # the default merge would coerce is never read, so it cannot stop the latch.
    root = home(tmp_path / "home")
    config = root / "config.yaml"
    config.write_text(text)
    _, owed = apply(root, target, PASS, m(), owed_ok=True)
    assert [o.kind for o in owed] == ["external"]
    assert config.read_text() == text + "onboarding:\n  run: true\n"


@pytest.mark.parametrize("target", ["0.22.0", "1.0.2"])
@pytest.mark.parametrize("dotenv", [None, "RUN_FLAG=false\n"])
def test_first_install_only_a_bool_vetoes(tmp_path, target, dotenv):
    # A substitution leaves a string (set or not); only a bool vetoes the fresh branch.
    root = home(tmp_path / "home")
    config = root / "config.yaml"
    config.write_text('onboarding: {run: "${RUN_FLAG}"}\n')
    if dotenv:
        (root / ".env").write_text(dotenv)
    _, owed = apply(root, target, PASS, m(), owed_ok=True)
    assert [o.kind for o in owed] == ["external"]
    assert "run: true" in config.read_text()


@pytest.mark.parametrize("case", ["denied", "directory"])
def test_failed_latch_is_scoped(tmp_path, case, monkeypatch):
    # v0.22.0 hermes_cli/free_tier_bootstrap.py:202-215: a failed latch is logged and the bootstrap
    # goes on; the next boot tries again. A local report, no rollback, no reservation notice.
    from hermes_upgrade.engine.home import View

    root = home(tmp_path / "home")
    config = root / "config.yaml"
    if case == "directory":
        config.unlink()
        config.mkdir()
        (config / "keep").write_text("x")
    else:
        write = View.write_bytes

        def denied(self, rel, data):
            if rel == "config.yaml":
                write(self, rel, data[:3])
                raise PermissionError("synthetic config stage denial")
            return write(self, rel, data)

        monkeypatch.setattr(View, "write_bytes", denied)
    _, owed = apply(root, "0.22.0", PASS, m(), owed_ok=True)
    assert [o.kind for o in owed] == ["damaged"] and "onboarding was not recorded" in owed[0].message
    if case == "directory":
        assert config.is_dir() and (config / "keep").read_text() == "x"
    else:
        assert config.read_text() == "model: x\n"


def test_crash_after_commit_intent(tmp_path):
    root = home(tmp_path / "home")
    crash_after_intent(root, "0.22.0", PASS)
    assert "run: true" in (root / "config.yaml").read_text()
