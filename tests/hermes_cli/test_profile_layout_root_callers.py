"""Callers that strip a ``profiles/<name>`` suffix agree with ``get_default_hermes_root()`` (#155595).

``HERMES_HOME=<root>/profiles/x/../w`` and ``<root>/profiles/w/sub/..`` are the profile ``w`` of ``<root>``;
``<root>/profiles/w`` and ``<root>`` itself pin that a home spelled without ``..`` reads as before.
"""

import os
import time
from pathlib import Path

import pytest

from agent.secret_sources.registry import _active_profile_name
from bots import relay, roster_probe
from gateway import hosted_rooms
from gateway.status import _profile_name_for_home
from hermes_cli import service_manager
from hermes_cli.setup_platforms import _profile_name_from_hermes_home
from persistence.sqlite.gateway._hosted_store import shared_state_path
from persistence_assembly import profile_scope
from terminal_backends.local_pythonpath import _build_hermes_repo_root_aliases
from tui_gateway import change_watcher
from tui_gateway.methods_bot_relay import _relay_root


def _service_dir(monkeypatch, home, root):
    monkeypatch.setenv("HERMES_HOME", home)
    return service_manager._profile_dir_for_gateway_service(f"{service_manager.S6_SERVICE_PREFIX}default"), root


def _shared_state(monkeypatch, home, root):
    return shared_state_path(Path(home)), root / "shared-state.db"


def _hosted_rooms_db(monkeypatch, home, root):
    return hosted_rooms.default_db_path(Path(home)), root / "shared-state.db"


def _repo_aliases(monkeypatch, home, root):
    repo = root.parent / "elsewhere" / "src"
    repo.mkdir(parents=True)
    try:
        (root / "src").symlink_to(repo, target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks on this host")
    return root / "src" in _build_hermes_repo_root_aliases(repo, repo, Path(home)), True


def _bot_relay_mailbox(monkeypatch, home, root):
    """The relay mailbox readers (the outbox watch, the hourly sweep, the stdio drain) find what message_agent
    queued in the sender's own folder, so they stay off the layout root, and all of them read
    ``relay.relay_mailbox_root(home)``. A plain ``profiles/w`` home pins main's choice, ``<root>``'s mailbox:
    that it misses w's own folder is older than this change."""
    (root / "profiles" / "w" / "sub").mkdir()  # the OS opens <root>/profiles/w/sub/.. only when sub exists
    monkeypatch.setenv("HERMES_HOME", home)
    monkeypatch.setattr(change_watcher, "_watcher_home", lambda: Path(home))
    monkeypatch.setattr(change_watcher, "_bot_relay_outbox_seen", 0)
    folder = root if Path(home) == root / "profiles" / "w" else profile_scope(home=Path(home)).profile_dir
    mailbox = relay.relay_mailbox_root(home)
    env = relay.enqueue_envelope(mailbox, target={"connection_id": "c", "profile": "p", "handle": "p"}, message="hi",
                                 sender_profile="w", sender_handle="w")
    signaled = change_watcher._bot_relay_outbox_sig() is not None
    old = time.time() - relay.STALE_AFTER_SECONDS - 1
    os.utime(relay.relay_root(mailbox) / relay.OUTBOX_DIR / f"{env['id']}.json", (old, old))
    return ((mailbox.resolve(), signaled, relay.cleanup_bot_relay_artifacts(), _relay_root()),
            (folder, True, 1, mailbox))


def _roster(monkeypatch, home, root):
    named = Path(home) != root
    return (roster_probe._hermes_root(Path(home)), roster_probe._profile_name(Path(home))), (root, "w" if named else "default")


def _setup_profile(monkeypatch, home, root):
    return _profile_name_from_hermes_home(Path(home)), "w" if Path(home) != root else None


def _secret_alias_profile(monkeypatch, home, root):
    monkeypatch.delenv("HERMES_PROFILE_NAME", raising=False)
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    return _active_profile_name(Path(home)), "w" if Path(home) != root else ""


def _gateway_status_profile(monkeypatch, home, root):
    return _profile_name_for_home(Path(home)), "w" if Path(home) != root else None


@pytest.mark.parametrize("spelling", ["{root}/profiles/x/../w", "{root}/profiles/w/sub/..", "{root}/profiles/w",
                                      "{root}"])
@pytest.mark.parametrize("site", [_service_dir, _shared_state, _hosted_rooms_db, _repo_aliases, _bot_relay_mailbox,
                                  _roster, _setup_profile, _secret_alias_profile, _gateway_status_profile],
                         ids=lambda f: f.__name__.strip("_"))
def test_profile_suffix_callers_find_the_layout_root(tmp_path, monkeypatch, site, spelling):
    root = (tmp_path / "custom").resolve()
    for name in ("x", "w"):
        (root / "profiles" / name).mkdir(parents=True)
    got, want = site(monkeypatch, spelling.format(root=root), root)
    assert got == want


def test_bot_relay_mailbox_reads_a_custom_home_in_place(tmp_path, monkeypatch):
    """A custom home outside ``profiles/`` (``<root>/custom``) is its own mailbox folder for every reader."""
    root = (tmp_path / "custom").resolve()
    for name in ("x", "w"):
        (root / "profiles" / name).mkdir(parents=True)
    (root / "custom").mkdir()
    got, want = _bot_relay_mailbox(monkeypatch, str(root / "custom"), root)
    assert got == want
    assert want[0] == root / "custom"
