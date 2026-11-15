"""``/skills approval`` and ``/memory approval``: set and show the write-approval scope.

``on`` gates every write, ``background`` exempts the user's own turns, ``off`` disables
the gate. Each setter (classic CLI, messaging gateway, TUI/desktop) persists exactly the keys the
shared parser hands it: the boolean ``write_approval`` and, for on/background, the string
``write_approval_scope``.
"""

import itertools
import threading
import types

import pytest
from ruamel.yaml.scalarstring import DoubleQuotedScalarString

import hermes_yaml as yaml


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


def _approval(subsystem, *words, setter=True):
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    from hermes_cli.config import get_config_path
    from hermes_cli.config_backend import write_config_keys

    captured = []

    def save(settings):  # records the mode AND persists it, so the post-save read-back sees it
        captured.append(dict(settings))
        write_config_keys(get_config_path(), {f"{subsystem}.{k}": v for k, v in settings.items()})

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


def test_classic_cli_setter_reports_a_refused_save(home, capsys, monkeypatch):
    """``save_config_values`` returns False (it has already said why) instead of raising; the handler
    must say nothing changed and never claim success."""
    import cli
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    calls = []
    monkeypatch.setattr(cli, "save_config_values", lambda updates, **kw: calls.append(kw) or False)
    handler = CLICommandsMixin.__new__(CLICommandsMixin)
    handler._handle_memory_command("/memory approval background")
    out = capsys.readouterr().out
    assert calls == [{"exact": True}]  # the refusal path (a False return), not a TypeError from the stub
    assert "memory.write_approval was not changed." in out and "set to 'on'" not in out and "Failed" not in out


@pytest.mark.parametrize("result", [True, False])
def test_settings_saver_hands_the_whole_mode_to_one_save(result):
    """Every key of the mode goes to ONE save call, and the writer's result is returned as is."""
    from hermes_cli.write_approval_commands import settings_saver

    calls = []

    def save_many(updates, *, exact):
        assert exact is True  # the exact-effect check rides with the one write
        calls.append(dict(updates))
        return result

    assert settings_saver(save_many, "skills")({"write_approval_scope": "background", "write_approval": True}) is result
    assert calls == [{"skills.write_approval_scope": "background", "skills.write_approval": True}]


def test_classic_cli_refused_write_changes_nothing(home, capsys, monkeypatch, caplog):
    """The config writer fails: nothing is written (one write, all or none), the gate keeps its old
    mode, and the user is told nothing changed."""
    import hermes_cli.config as cfg
    import hermes_cli.config_backend as backend
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    c = cfg.load_config()
    c["skills"] = {**c.get("skills", {}), "write_approval": False, "write_approval_scope": "all"}
    cfg.save_config(c)
    before = (home / "config.yaml").read_bytes()

    def refuse(path, updates, **_):
        raise OSError("disk full")

    monkeypatch.setattr(backend, "write_config_keys", refuse)
    CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command("/skills approval background")
    out = capsys.readouterr().out
    assert "skills.write_approval was not changed." in out and "set to 'on'" not in out
    assert "Failed to save config: disk full" in caplog.text  # the reason, not only a traceback
    assert (home / "config.yaml").read_bytes() == before
    from approval import write_approval as wa
    assert wa.write_approval_enabled(wa.SKILLS) is False
    assert wa.write_approval_scope(wa.SKILLS) == "all"


def _count_replacements(monkeypatch):
    from utils import files

    replaced, real_dump = [], files._roundtrip_dump

    def dump(path, *args, **kwargs):
        replaced.append(path)
        return real_dump(path, *args, **kwargs)

    monkeypatch.setattr(files, "_roundtrip_dump", dump)
    return replaced


@pytest.mark.parametrize("word", ["background", "on"])
def test_classic_cli_saves_the_mode_in_one_file_replacement(home, capsys, monkeypatch, word):
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    replaced = _count_replacements(monkeypatch)
    CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command(f"/skills approval {word}")
    assert "set to 'on'" in capsys.readouterr().out
    assert len(replaced) == 1
    saved = _saved(home)["skills"]
    assert saved["write_approval"] is True
    assert saved["write_approval_scope"] == ("background" if word == "background" else "all")


def test_write_config_keys_is_one_file_replacement_for_the_file_backend(home, monkeypatch):
    """The file backend applies several keys (sets and removals) in one load/dump."""
    from hermes_cli.config_backend import write_config_keys

    path = home / "config.yaml"
    path.write_text("# keep me\nskills:\n  write_approval: false\n  stale: 1\n", encoding="utf-8")
    replaced = _count_replacements(monkeypatch)
    write_config_keys(path, {"skills.write_approval": True, "skills.write_approval_scope": "background",
                             "skills.stale": None})
    assert len(replaced) == 1
    text = path.read_text(encoding="utf-8")
    assert "# keep me" in text
    assert yaml.safe_load(text)["skills"] == {"write_approval": True, "write_approval_scope": "background"}


def test_one_replacement_keeps_a_mapping_set_earlier_in_the_same_batch(home):
    """A batch that sets a mapping and then a key under it keeps both (the second edit descends into
    the first, never replaces it)."""
    from utils import atomic_roundtrip_yaml_update_many

    path = home / "config.yaml"
    path.write_text("agent: {}\n", encoding="utf-8")
    atomic_roundtrip_yaml_update_many(path, {"x": {"a": 1}, "x.b": 2})
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["x"] == {"a": 1, "b": 2}


def test_file_backend_applies_sets_then_unsets_in_one_replacement(home):
    """Overlapping edits keep the order separate writes had: every set, then every unset."""
    from hermes_cli.config_backend import Changes, write_changes

    path = home / "config.yaml"
    path.write_text("keep: 1\n", encoding="utf-8")
    write_changes(path, Changes(set={"x": {"a": 1}, "x.b": 2}, unset=("x",)))
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {"keep": 1}


@pytest.mark.parametrize("word", ["on", "background", "off"])
def test_a_literal_dotted_key_refuses_the_mode(home, capsys, word):
    """A top-level ``"skills.write_approval_scope"`` / ``"skills.write_approval"`` key: the keyed writer
    would update it while the gate and command discovery read the nested entry, so the exact write
    refuses and changes nothing (for every word that writes the shadowed key)."""
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    for literal in ("skills.write_approval_scope", "skills.write_approval"):
        text = f"{literal}: bogus\nskills:\n  write_approval: true\n  write_approval_scope: background\n"
        (home / "config.yaml").write_text(text, encoding="utf-8")
        writes_it = literal == "skills.write_approval" or word != "off"
        CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command(f"/skills approval {word}")
        out = capsys.readouterr().out
        if writes_it:
            assert "layout" in out and literal in out and "skills.write_approval was not changed." in out
            assert (home / "config.yaml").read_text(encoding="utf-8") == text
        else:
            assert "set to 'off'" in out


@pytest.mark.parametrize("text, mode", [
    ("skills.write_approval_scope: all\nskills:\n  write_approval: true\n  write_approval_scope: background\n",
     (True, "background")),
    ("skills.write_approval: false\nskills:\n  write_approval: true\n", (True, "all")),  # main read nested too
])
def test_the_gate_reads_the_nested_entry(home, text, mode):
    from approval import write_approval as wa

    (home / "config.yaml").write_text(text, encoding="utf-8")
    assert wa.write_approval_mode(wa.SKILLS) == mode


def test_one_replacement_matches_separate_writes_for_a_shared_mapping(home):
    """A dict placed under two keys earlier in the batch, then edited under one of them: the batch
    publishes exactly the text the same keys written one by one publish (whatever main's
    single-key write does with the shared dict, the batch does too)."""
    from utils import atomic_roundtrip_yaml_update, atomic_roundtrip_yaml_update_many

    batch, separate = home / "config.yaml", home / "separate.yaml"
    for path in (batch, separate):
        path.write_text("agent: {}\n", encoding="utf-8")
    shared = {"m": 1}
    atomic_roundtrip_yaml_update_many(batch, [("x", {"a": shared, "b": shared}), ("x.a.n", 2)])
    shared = {"m": 1}
    atomic_roundtrip_yaml_update(separate, "x", {"a": shared, "b": shared})
    atomic_roundtrip_yaml_update(separate, "x.a.n", 2)
    assert batch.read_text(encoding="utf-8") == separate.read_text(encoding="utf-8")
    assert yaml.safe_load(batch.read_text(encoding="utf-8"))["x"]["a"] == {"m": 1, "n": 2}


@pytest.mark.parametrize("word", ["on", "background"])
def test_a_pinned_key_refuses_the_whole_mode(monkeypatch, word):
    """The managed scope pins the scope: the mode is refused whole and nothing is saved (every setter
    goes through this handler), instead of saving the gate and confirming a mode not in effect."""
    from hermes_cli import managed_scope
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    monkeypatch.setattr(managed_scope, "managed_config_keys", lambda: {"skills.write_approval_scope": "background"})
    saved = []
    out = handle_pending_subcommand("skills", ["approval", word], set_mode_fn=lambda settings: saved.append(settings))
    assert "managed by your administrator" in out and "skills.write_approval was not changed." in out
    assert saved == []


def test_off_still_works_when_only_the_scope_is_pinned(monkeypatch):
    from hermes_cli import managed_scope
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    monkeypatch.setattr(managed_scope, "managed_config_keys", lambda: {"skills.write_approval_scope": "background"})
    saved = []
    out = handle_pending_subcommand("skills", ["approval", "off"], set_mode_fn=lambda settings: saved.append(settings))
    assert out == "skills.write_approval set to 'off'." and saved == [{"write_approval": False}]


def test_batch_values_are_independent_like_separate_writes(home):
    """Separate writes reload between keys, so two keys set from one dict get independent data; the
    one-replacement batch must too (an edit under one key never shows under the other)."""
    from utils import atomic_roundtrip_yaml_update_many

    path = home / "config.yaml"
    path.write_text("agent: {}\n", encoding="utf-8")
    d = {"a": 1}
    atomic_roundtrip_yaml_update_many(path, [("x", d), ("y", d), ("x.b", 2)])
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["x"] == {"a": 1, "b": 2} and saved["y"] == {"a": 1} and d == {"a": 1}


def test_batch_of_no_op_removals_writes_nothing(tmp_path):
    """Removing a key under a missing parent publishes nothing, as a single-key write never did."""
    from utils import atomic_roundtrip_yaml_update_many

    path = tmp_path / "config.yaml"
    atomic_roundtrip_yaml_update_many(path, [("missing.leaf", None), ("other.leaf", None)])
    assert not path.exists()


@pytest.mark.parametrize("text", [
    "memory: &a\n  write_approval: true\nskills: *a\n",                          # alias
    "skills: &s\n  write_approval: true\nmemory:\n  <<: *s\n",                   # merged INTO another section
    "base: &b\n  skills:\n    write_approval: true\n<<: *b\n",                   # inherited by the root
])
def test_a_write_that_would_change_another_section_is_refused(home, capsys, text):
    """The resolved config would change outside skills, so the exact write refuses: the file (and
    every other gate) stays as it was."""
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    (home / "config.yaml").write_text(text, encoding="utf-8")
    CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command("/skills approval background")
    out = capsys.readouterr().out
    assert "layout" in out and "skills.write_approval was not changed." in out
    assert (home / "config.yaml").read_text(encoding="utf-8") == text


def test_a_section_merging_from_another_is_written_in_place(home, capsys):
    """``skills: {<<: *b}``: the write lands in skills' own keys and changes nothing else, so it is
    exact and takes effect (no blanket refusal of YAML features)."""
    from approval import write_approval as wa
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    (home / "config.yaml").write_text("base: &b\n  write_approval: false\nskills:\n  <<: *b\n", encoding="utf-8")
    CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command("/skills approval background")
    assert "set to 'on' (background writes only" in capsys.readouterr().out
    assert wa.write_approval_mode(wa.SKILLS) == (True, "background")
    assert yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["base"] == {"write_approval": False}


def test_never_confirms_a_mode_that_is_not_in_effect(home, monkeypatch):
    """An edit lands between the pre-save check and the write (a shadowing literal key): the reply
    reports the mode actually in effect instead of confirming the requested one."""
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    path = home / "config.yaml"
    path.write_text("skills:\n  write_approval: true\n  write_approval_scope: background\n", encoding="utf-8")

    def racing_save(settings):  # an editor adds the literal key, then the keyed write targets it
        path.write_text("skills.write_approval_scope: all\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
        from hermes_cli.config_backend import write_config_keys
        write_config_keys(path, {f"skills.{k}": v for k, v in settings.items()})

    out = handle_pending_subcommand("skills", ["approval", "on"], set_mode_fn=racing_save)
    assert "set to 'on'" not in out
    assert "the mode in effect is on (background writes only" in out


@pytest.mark.parametrize("text, pairs", [
    ("x: &a\n  n:\n    old: 1\ny:\n  <<: *a\n", [("x.n", {"new": 2}), ("y.n.add", 3)]),
    ("agent: {}\n", [("x", {"a": 1}), ("y", {"a": 1}), ("x.b", 2), ("missing.leaf", None)]),
    ("s: &s\n  k: 1\nm:\n  <<: *s\n", [("s.k", 2), ("m.j", 3), ("m.k", 4)]),
    ("agent: {}\n", [("x", {"a": DoubleQuotedScalarString("old")}), ("x.a", "new")]),  # quote style kept
    ("s: &s\n  k: 1\nm:\n  <<: *s\n", [("m.j", 3), ("m.k", 4)]),  # merge kept; reload orders m's own keys
    ("a:\n  # note a\n  b: 1  # eol\n# banner c\nc:\n  d: 2\n", [("m.j", 3), ("a", {"q": 1})]),  # comments
])
def test_batch_equals_the_same_keys_written_one_by_one(tmp_path, text, pairs):
    """Anchors, aliases and '<<' merges included: one replacement == sequential single-key writes.
    When one of those writes refuses (main's read-back check on '<<' merges), the batch refuses
    with the same error and writes nothing, not even the steps before it."""
    from utils import atomic_roundtrip_yaml_update, atomic_roundtrip_yaml_update_many

    one, seq = tmp_path / "one.yaml", tmp_path / "seq.yaml"
    one.write_text(text, encoding="utf-8")
    seq.write_text(text, encoding="utf-8")
    refused = None
    for key, value in pairs:
        try:
            atomic_roundtrip_yaml_update(seq, key, value)
        except RuntimeError as exc:
            refused = exc
            break
    if refused is None:
        atomic_roundtrip_yaml_update_many(one, pairs)
        assert one.read_text(encoding="utf-8") == seq.read_text(encoding="utf-8")
    else:
        with pytest.raises(type(refused), match="would have been rewritten incorrectly"):
            atomic_roundtrip_yaml_update_many(one, pairs)
        assert one.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("refused", [True, False])
def test_an_unparsable_refused_step_reports_the_read_back_refusal(tmp_path, monkeypatch, refused):
    """exact=True and a refused step whose text does not even parse: the layout check cannot read
    it, so the read-back refusal is raised; without a refusal a parse error is not swallowed."""
    import hermes_yaml
    from utils import files

    path = tmp_path / "c.yaml"
    path.write_text("a: 1\n", encoding="utf-8")

    def unreadable(*_args):
        raise hermes_yaml.YAMLError("unparsable")

    monkeypatch.setattr(files, "_require_exact_effect", unreadable)
    monkeypatch.setattr(files, "_readback_refusal",
                        lambda *_a: RuntimeError("would have been rewritten incorrectly") if refused else None)
    with pytest.raises(RuntimeError if refused else hermes_yaml.YAMLError):
        files.atomic_roundtrip_yaml_update_many(path, {"a": 2}, exact=True)
    assert path.read_text(encoding="utf-8") == "a: 1\n"


def test_an_exact_batch_refused_early_is_judged_on_the_steps_it_applied(tmp_path, monkeypatch):
    """The first of two keys refuses: the layout check judges that one step (which is exact here),
    so the caller gets the read-back refusal, not a layout error for the key never applied."""
    from utils import files

    path = tmp_path / "c.yaml"
    path.write_text("a: 1\n", encoding="utf-8")
    monkeypatch.setattr(files, "_readback_refusal",
                        lambda *_a: RuntimeError("would have been rewritten incorrectly"))
    with pytest.raises(RuntimeError, match="rewritten incorrectly"):
        files.atomic_roundtrip_yaml_update_many(path, [("a", 2), ("b", 3)], exact=True)
    assert path.read_text(encoding="utf-8") == "a: 1\n"


def test_a_refused_middle_step_refuses_the_batch(tmp_path):
    """Steps before a refused one are not published either (one replacement or none)."""
    from utils import atomic_roundtrip_yaml_update_many

    text = "s: &s\n  k: 1\nm:\n  <<: *s\n"
    path = tmp_path / "c.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(RuntimeError, match="would have been rewritten incorrectly"):
        atomic_roundtrip_yaml_update_many(path, [("other", 1), ("s.k", 2), ("more", 3)])
    assert path.read_text(encoding="utf-8") == text


def test_an_edit_after_the_pre_save_check_is_refused_by_the_write(home, capsys, monkeypatch):
    """An editor adds a shadowing literal key AFTER the pre-save check: the keyed write validates the
    document it loaded, refuses whole, and the command says it was not changed (no mode goes live)."""
    import hermes_cli.write_approval_commands as wac
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    path = home / "config.yaml"
    path.write_text("skills:\n  write_approval: false\n  write_approval_scope: background\n", encoding="utf-8")

    def check_then_editor_edits(subsystem, settings):
        path.write_text("skills.write_approval_scope: background\n" + path.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(wac, "_managed_refusal", check_then_editor_edits)
    CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command("/skills approval on")
    out = capsys.readouterr().out
    assert "layout" in out and "skills.write_approval was not changed." in out and "set to 'on'" not in out
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["skills"] == {"write_approval": False, "write_approval_scope": "background"}
    assert saved["skills.write_approval_scope"] == "background"


@pytest.mark.parametrize("text, ok", [
    ("a: 1\n", True),
    ("x: &x {k: 1}\nz: *x\n", False),            # alias: y would change too
    ("x: &x {k: 1}\nz:\n  <<: *x\n", False),     # merged into y
    ("x.k: 1\nx: {k: 1}\n", False),               # literal key captures the write
    ("b: &b {j: 0}\nx:\n  <<: *b\n", True),      # x merges FROM b: own key, b unchanged
    ("x: &x {k: 2.0}\nz: *x\n", False),          # z's 2.0 would become int 2: equal in Python, not the same value
    ("x: [a, b]\n", False),                        # existing non-mapping parent would be discarded
    ("x: {k: 1}\nmetric: .nan\n", True),          # an unchanged NaN elsewhere is not a difference
])
def test_exact_write_refuses_any_resolved_side_effect(tmp_path, text, ok):
    from utils import atomic_roundtrip_yaml_update_many
    from utils.files import RoundtripLayoutError

    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    if ok:
        atomic_roundtrip_yaml_update_many(path, {"x.k": 2}, exact=True)
        assert yaml.safe_load(path.read_text(encoding="utf-8"))["x"]["k"] == 2
    else:
        with pytest.raises(RoundtripLayoutError):
            atomic_roundtrip_yaml_update_many(path, {"x.k": 2}, exact=True)
        assert path.read_text(encoding="utf-8") == text


def test_tui_setter_uses_the_exact_write(home):
    """The TUI setter is the same exact keyed write: a layout it would spread to memory is refused."""
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tui_gateway.methods_tools import _write_approval_mode_setter

    text = "memory: &a\n  write_approval: true\nskills: *a\n"
    (home / "config.yaml").write_text(text, encoding="utf-8")
    out = handle_pending_subcommand("skills", ["approval", "off"], set_mode_fn=_write_approval_mode_setter("skills"))
    assert "layout" in out and "skills.write_approval was not changed." in out
    assert (home / "config.yaml").read_text(encoding="utf-8") == text


def test_save_config_values_logs_other_value_errors_as_main_did(home, capsys, monkeypatch, caplog):
    """Only a layout refusal is printed; any other ConfigValueError (e.g. a remote value check) keeps
    main's handling: logged with its reason, nothing printed, False returned."""
    import cli
    import hermes_cli.config_backend as backend

    def refuse(path, updates, **_):
        raise backend.ConfigValueError("value not storable")

    monkeypatch.setattr(backend, "write_config_keys", refuse)
    assert cli.save_config_values({"skills.write_approval": True}) is False
    assert capsys.readouterr().out == ""
    assert "Failed to save config: value not storable" in caplog.text


def test_exact_write_keeps_scalar_kinds_apart(home, capsys):
    """``True == 1`` in Python, but the gate reads them differently: an aliased memory gate of ``1``
    turning into ``true`` is a change to memory, so the skills write is refused."""
    from hermes_cli.cli_commands_mixin import CLICommandsMixin

    text = "memory: &a\n  write_approval: 1\n  write_approval_scope: all\nskills: *a\n"
    (home / "config.yaml").write_text(text, encoding="utf-8")
    CLICommandsMixin.__new__(CLICommandsMixin)._handle_skills_command("/skills approval on")
    out = capsys.readouterr().out
    assert "layout" in out and "skills.write_approval was not changed." in out
    assert (home / "config.yaml").read_text(encoding="utf-8") == text


def test_exact_write_refuses_a_document_before_publishing_anything(home):
    from hermes_cli.config_backend import Changes, ConfigValueError, FileBackend

    path = home / "config.yaml"
    path.write_text("skills:\n  write_approval: true\n", encoding="utf-8")
    with pytest.raises(ConfigValueError):
        FileBackend.write_path(path, Changes(document={"skills": {"write_approval": False}},
                                             set={"skills.write_approval": True}, exact=True))
    assert path.read_text(encoding="utf-8") == "skills:\n  write_approval: true\n"


def test_exact_no_op_removal_is_still_checked(tmp_path):
    """``a.b: 0`` literal beside nested ``a: {b: {k: 1}}``: removing ``a.b.k`` follows the literal
    scalar and publishes nothing, yet nested k stays: a no-op that is not the requested effect.
    (Not ``x.y``: YAML 1.1 reads a bare ``y`` key as True.)"""
    from utils import atomic_roundtrip_yaml_update_many
    from utils.files import RoundtripLayoutError

    path = tmp_path / "config.yaml"
    text = "a.b: 0\na:\n  b:\n    k: 1\n"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(RoundtripLayoutError):
        atomic_roundtrip_yaml_update_many(path, [("a.b.k", None)], exact=True)
    assert path.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("root", ["false\n", "- a\n- b\n"])
def test_exact_write_refuses_a_non_mapping_root(tmp_path, root):
    from utils import atomic_roundtrip_yaml_update_many
    from utils.files import RoundtripLayoutError

    path = tmp_path / "config.yaml"
    path.write_text(root, encoding="utf-8")
    with pytest.raises(RoundtripLayoutError):
        atomic_roundtrip_yaml_update_many(path, [("skills.write_approval", True)], exact=True)
    assert path.read_text(encoding="utf-8") == root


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
    the {key: value} a single read-modify-write of config.yaml applies."""
    from hermes_cli.write_approval_commands import _APPROVAL_SETTINGS, settings_saver

    writes = []
    settings_saver(lambda updates, **_: writes.append(dict(updates)) or True, "skills")(dict(_APPROVAL_SETTINGS[word]))
    return [{key.split(".", 1)[1]: value for key, value in w.items()} for w in writes]


def test_two_sessions_saving_at_once_always_leave_one_requested_mode():
    """Every Hermes config write is an unlocked read-modify-write of the whole file (the gateway's
    setter, and each file-backend write). Model two sessions on one profile as read and write events
    of their file replacements, in every possible order, from every starting state: the result is
    always exactly one of the two REQUESTED modes, never a mix neither session asked for. (The
    losing session's confirmation can be stale; that is config-wide last-writer-wins.)"""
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


def test_tui_dispatch_persists_both_keys(home):
    from tui_gateway import server

    server._sessions["sid-scope"] = _tui_session(home)
    try:
        res = server._methods["command.dispatch"](
            "d1", {"name": "skills", "arg": "approval background", "session_id": "sid-scope"})
        assert "set to 'on'" in res["result"]["output"], res
    finally:
        server._sessions.pop("sid-scope", None)
    saved = _saved(home)["skills"]
    assert saved.get("write_approval") is True and saved.get("write_approval_scope") == "background"
