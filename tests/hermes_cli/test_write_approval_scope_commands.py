"""``/skills approval`` and ``/memory approval``: set and show the write-approval scope.

``on`` gates every write, ``background`` exempts the user's own turns, ``off`` disables
the gate. Each setter (classic CLI, messaging gateway, TUI/desktop) persists exactly the keys the
shared parser hands it (the boolean ``write_approval`` and, for on/background, the string
``write_approval_scope``) in ONE ``ConfigStore.patch_keys`` write.
"""

import itertools
import threading
import types

import pytest

import hermes_yaml as yaml


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


def _approval(subsystem, *words, setter=True):
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    from hermes_cli.config_store import ConfigStore

    captured = []

    def save(settings):  # records the mode AND persists it, so the post-save read-back sees it
        captured.append(dict(settings))
        ConfigStore.active().patch_keys(set_keys={f"{subsystem}.{k}": v for k, v in settings.items()})

    out = handle_pending_subcommand(subsystem, ["approval", *words], set_mode_fn=save if setter else None)
    return out, captured


@pytest.mark.parametrize("word", ["background", "background_review", "background_only", "BACKGROUND"])
def test_background_sets_the_gate_on_with_background_scope(home, word):
    out, captured = _approval("skills", word)
    assert captured == [{"write_approval_scope": "background", "write_approval": True}]
    # Scope first: a per-key setter failing half way leaves the old gate with the new scope, never
    # a gate narrower than both the old and the requested state.
    assert list(captured[0]) == ["write_approval_scope", "write_approval"]
    assert "set to 'on' (background writes only; your own turns apply directly)" in out


@pytest.mark.parametrize("word", ["on", "true", "enable"])
def test_on_resets_the_scope_to_all(home, word):
    out, captured = _approval("memory", word)
    assert captured == [{"write_approval_scope": "all", "write_approval": True}]
    assert list(captured[0]) == ["write_approval_scope", "write_approval"]
    assert "set to 'on' (all writes)" in out


def test_off_turns_the_gate_off_and_leaves_the_scope(home):
    out, captured = _approval("skills", "off")
    assert captured == [{"write_approval": False}]
    assert "set to 'off'" in out


def test_invalid_value_is_refused_without_writing(home):
    out, captured = _approval("skills", "sometimes")
    assert captured == []
    assert "Invalid value 'sometimes'" in out and "background" in out


def test_without_a_setter_it_prints_every_config_command(home):
    out, _ = _approval("skills", "background", setter=False)
    assert out.splitlines()[1:] == ["  hermes config set skills.write_approval_scope background",
                                    "  hermes config set skills.write_approval true"]


def test_setter_failure_is_reported(home):
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    def _boom(_settings):
        raise OSError("read-only config")

    out = handle_pending_subcommand("skills", ["approval", "background"], set_mode_fn=_boom)
    assert "Failed to set skills.write_approval" in out and "read-only config" in out


def test_a_setter_returning_false_is_reported_as_not_changed(home):
    """The ``set_mode_fn`` contract: False means the setter refused before writing and already said
    why, so the handler must say nothing changed and never confirm the mode."""
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    out = handle_pending_subcommand("skills", ["approval", "background"], set_mode_fn=lambda _settings: False)
    assert out == "skills.write_approval was not changed."


@pytest.mark.parametrize(("config", "line"), [
    ({}, "skills.write_approval = off"),
    ({"write_approval": True}, "skills.write_approval = on (all writes)"),
    ({"write_approval": True, "write_approval_scope": "background"},
     "skills.write_approval = on (background writes only; your own turns apply directly)"),
    ({"write_approval": True, "write_approval_scope": "bogus"}, "skills.write_approval = on (all writes)"),
    ({"write_approval": False, "write_approval_scope": "background"}, "skills.write_approval = off"),
])
def test_state_line_names_the_scope(home, config, line):
    import hermes_cli.config as cfg

    c = cfg.load_config()
    c["skills"] = {**c.get("skills", {}), **config}
    cfg.save_config(c)
    out, _ = _approval("skills")
    assert out.splitlines()[0] == line


def _saved(home):
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize(("word", "expected"), [
    ("background", {"write_approval": True, "write_approval_scope": "background"}),
    ("on", {"write_approval": True, "write_approval_scope": "all"}),
])
def test_classic_cli_setter_persists_both_keys(home, capsys, word, expected):
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    handler = CLICommandsMixin.__new__(CLICommandsMixin)
    handler._handle_skills_command(f"/skills approval {word}")
    assert "set to 'on'" in capsys.readouterr().out
    saved = _saved(home)["skills"]
    assert {k: saved.get(k) for k in expected} == expected



class _RecordingStore:
    def __init__(self, error=None):
        self.writes, self.error = [], error

    def patch_keys(self, *, set_keys=None, unset_keys=(), **_):
        assert not tuple(unset_keys)
        self.writes.append(dict(set_keys))
        if self.error:
            raise self.error


@pytest.mark.parametrize("word", ["background", "on", "off"])
def test_store_saver_hands_the_whole_mode_to_one_patch_keys(word):
    """Every key of the mode goes to ONE ``patch_keys`` call on the store resolved at save time."""
    from hermes_cli.write_approval_commands import _APPROVAL_SETTINGS, store_saver

    store = _RecordingStore()
    store_saver("skills", lambda: store)(dict(_APPROVAL_SETTINGS[word]))
    assert store.writes == [{f"skills.{k}": v for k, v in _APPROVAL_SETTINGS[word].items()}]


def test_classic_cli_failed_write_changes_nothing(home, capsys, monkeypatch):
    """The config write fails: the gate keeps its old mode and the user is told why, never a
    confirmation."""
    import hermes_cli.config as cfg
    from hermes_cli.cli_commands_mixin import CLICommandsMixin
    from hermes_cli.config_store import ConfigStore

    c = cfg.load_config()
    c["skills"] = {**c.get("skills", {}), "write_approval": False, "write_approval_scope": "all"}
    cfg.save_config(c)
    before = (home / "config.yaml").read_bytes()

    def refuse(self, **_):
        raise OSError("disk full")

    monkeypatch.setattr(ConfigStore, "patch_keys", refuse)
    CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command("/skills approval background")
    out = capsys.readouterr().out
    assert "Failed to set skills.write_approval: disk full" in out and "set to 'on'" not in out
    assert (home / "config.yaml").read_bytes() == before
    from approval import write_approval as wa
    assert wa.write_approval_mode(wa.SKILLS) == (False, "all")


@pytest.mark.parametrize("word", ["background", "on"])
def test_classic_cli_saves_the_mode_in_one_patch_keys_write(home, capsys, monkeypatch, word):
    from hermes_cli.cli_commands_mixin import CLICommandsMixin
    from hermes_cli.config_store import ConfigStore

    calls, real = [], ConfigStore.patch_keys

    def patch_keys(self, **kwargs):
        calls.append(kwargs)
        return real(self, **kwargs)

    monkeypatch.setattr(ConfigStore, "patch_keys", patch_keys)
    CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command(f"/skills approval {word}")
    assert "set to 'on'" in capsys.readouterr().out
    assert len(calls) == 1
    saved = _saved(home)["skills"]
    assert saved["write_approval"] is True
    assert saved["write_approval_scope"] == ("background" if word == "background" else "all")


@pytest.mark.parametrize("word", ["on", "background"])
def test_a_managed_key_refuses_the_whole_mode(home, capsys, monkeypatch, word):
    """The managed scope pins the scope key: the config store refuses the whole write before
    anything is saved, and the user is told nothing changed (not a gate saved without its scope)."""
    from hermes_cli import managed_scope
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    (home / "config.yaml").write_text("skills:\n  write_approval: false\n", encoding="utf-8")
    monkeypatch.setattr(managed_scope, "managed_config_keys", lambda: {"skills.write_approval_scope": "background"})
    CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command(f"/skills approval {word}")
    out = capsys.readouterr().out
    assert "managed by your administrator" in out and "skills.write_approval was not changed." in out
    assert "set to 'on'" not in out
    assert (home / "config.yaml").read_text(encoding="utf-8") == "skills:\n  write_approval: false\n"


def test_off_still_works_when_only_the_scope_is_managed(home, capsys, monkeypatch):
    from hermes_cli import managed_scope
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    monkeypatch.setattr(managed_scope, "managed_config_keys", lambda: {"skills.write_approval_scope": "background"})
    CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command("/skills approval off")
    assert "set to 'off'" in capsys.readouterr().out
    assert _saved(home)["skills"]["write_approval"] is False


@pytest.mark.parametrize("text, mode", [
    ("skills.write_approval_scope: all\nskills:\n  write_approval: true\n  write_approval_scope: background\n",
     (True, "background")),
    ("skills.write_approval: false\nskills:\n  write_approval: true\n", (True, "all")),  # main read nested too
])
def test_the_gate_reads_the_nested_entry(home, text, mode):
    from approval import write_approval as wa

    (home / "config.yaml").write_text(text, encoding="utf-8")
    assert wa.write_approval_mode(wa.SKILLS) == mode


def test_never_confirms_a_mode_that_is_not_in_effect(home, monkeypatch):
    """An edit lands between the pre-save check and the write (a shadowing literal key): the reply
    reports the mode actually in effect instead of confirming the requested one."""
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    path = home / "config.yaml"
    path.write_text("skills:\n  write_approval: true\n  write_approval_scope: background\n", encoding="utf-8")

    def racing_save(settings):  # an editor adds the literal key, then the keyed write targets it
        path.write_text("skills.write_approval_scope: all\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
        from hermes_cli.config_store import ConfigStore
        ConfigStore.for_path(path).patch_keys(set_keys={f"skills.{k}": v for k, v in settings.items()})

    out = handle_pending_subcommand("skills", ["approval", "on"], set_mode_fn=racing_save)
    assert "set to 'on'" not in out
    assert "the mode in effect is on (background writes only" in out


@pytest.mark.parametrize("word", ["on", "background"])
def test_a_shadowing_literal_dotted_key_is_reported_not_confirmed(home, capsys, word):
    """A top-level literal ``"skills.write_approval_scope"`` key takes the keyed write (main's
    navigation prefers an existing literal key) while the gate reads the nested entry: the reply
    names the mode actually in effect instead of confirming the requested one."""
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    other = "all" if word == "background" else "background"
    (home / "config.yaml").write_text(
        f"skills.write_approval_scope: bogus\nskills:\n  write_approval: true\n  write_approval_scope: {other}\n",
        encoding="utf-8")
    CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command(f"/skills approval {word}")
    out = capsys.readouterr().out
    assert "set to 'on'" not in out and "was saved, but the mode in effect is on" in out


def _interleavings(a, b):
    if not a or not b:
        yield list(a) + list(b)
        return
    for rest in _interleavings(a[1:], b):
        yield [a[0], *rest]
    for rest in _interleavings(a, b[1:]):
        yield [b[0], *rest]


def _mode(state):
    if not state["write_approval"]:
        return "off"
    return "background" if state["write_approval_scope"] == "background" else "all"


def _replacements(word):
    """The file writes one /skills approval <word> makes, taken from the real saver: each element is
    the {key: value} a single ``patch_keys`` write of config.yaml applies."""
    from hermes_cli.write_approval_commands import _APPROVAL_SETTINGS, store_saver

    store = _RecordingStore()
    store_saver("skills", lambda: store)(dict(_APPROVAL_SETTINGS[word]))
    return [{key.split(".", 1)[1]: value for key, value in w.items()} for w in store.writes]


def test_two_sessions_saving_at_once_always_leave_one_requested_mode():
    """Model two sessions on one profile as read and write events of their config writes, in every
    possible order (as if nothing serialized them), from every starting state: because each mode is
    ONE write, the result is always one of the two REQUESTED modes, never a mix neither session
    asked for. (The losing session's confirmation can be stale; that is last-writer-wins.)"""
    modes = {"on": "all", "background": "background", "off": "off"}
    starts = [{"write_approval": wa, "write_approval_scope": sc}
              for wa in (False, True) for sc in ("all", "background")]
    for first, second in itertools.product(modes, repeat=2):
        events = []
        for session, word in (("a", first), ("b", second)):
            seq = []
            for n, keys in enumerate(_replacements(word)):
                seq += [(session, n, "read", keys), (session, n, "write", keys)]
            events.append(seq)
        for start in starts:
            for order in _interleavings(*events):
                state, snapshots = dict(start), {}
                for session, n, kind, keys in order:
                    if kind == "read":
                        snapshots[session, n] = dict(state)
                    else:
                        state = {**snapshots[session, n], **keys}
                assert _mode(state) in {modes[first], modes[second]}, (first, second, start, order)


def _tui_session(home):
    return {"agent": types.SimpleNamespace(), "session_key": "session-key", "history": [],
            "history_lock": threading.Lock(), "history_version": 0, "running": False,
            "attached_images": [], "image_counter": 0, "cols": 80, "slash_worker": None,
            "show_reasoning": False, "tool_progress_mode": "all", "profile_home": str(home)}


def test_tui_dispatch_persists_both_keys_in_one_patch_keys_write(home, monkeypatch):
    """The TUI setter, run as the TUI runs it (command.dispatch inside the session's profile scope):
    ONE ConfigStore.patch_keys write of both keys to that profile's config.yaml."""
    from hermes_cli.config_store import ConfigStore
    from tui_gateway import server

    calls, real = [], ConfigStore.patch_keys

    def patch_keys(self, **kwargs):
        calls.append((self.config_path, kwargs))
        return real(self, **kwargs)

    monkeypatch.setattr(ConfigStore, "patch_keys", patch_keys)
    server._sessions["sid-scope"] = _tui_session(home)
    try:
        res = server._methods["command.dispatch"](
            "d1", {"name": "skills", "arg": "approval background", "session_id": "sid-scope"})
        assert "set to 'on'" in res["result"]["output"], res
    finally:
        server._sessions.pop("sid-scope", None)
    assert calls == [(home / "config.yaml", {"set_keys": {"skills.write_approval_scope": "background",
                                                          "skills.write_approval": True}, "unset_keys": ()})]
    saved = _saved(home)["skills"]
    assert saved.get("write_approval") is True and saved.get("write_approval_scope") == "background"
