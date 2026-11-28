"""A oneshot session row is always named: explicit caller, env, cron, parent script, terminal."""

from agent import oneshot_caller


def _no_parent(monkeypatch):
    monkeypatch.setattr(oneshot_caller, "_parent_caller_label", lambda: "")


def test_explicit_caller_is_stored_exactly(monkeypatch):
    _no_parent(monkeypatch)

    assert oneshot_caller.resolve_oneshot_caller("nightly-vault-audit", environ={}) == "nightly-vault-audit"


def test_env_caller_wins_over_the_derived_label(monkeypatch):
    monkeypatch.setattr(oneshot_caller, "_parent_caller_label", lambda: "script:parent.py")

    tag = oneshot_caller.resolve_oneshot_caller(None, environ={"HERMES_ONESHOT_CALLER": "relay:daily-brief"})

    assert tag == "relay:daily-brief"


def test_cron_context_is_named(monkeypatch):
    _no_parent(monkeypatch)

    assert oneshot_caller.resolve_oneshot_caller(None, environ={"HERMES_CRON_SESSION": "1"}) == "cron"


def test_parent_script_is_named(monkeypatch):
    monkeypatch.setattr(oneshot_caller, "_parent_caller_label", lambda: "script:relay.py")

    assert oneshot_caller.resolve_oneshot_caller(None, environ={}) == "script:relay.py"


def test_fallback_is_never_blank(monkeypatch):
    _no_parent(monkeypatch)
    monkeypatch.setattr(oneshot_caller.sys.stdin, "isatty", lambda: False)

    assert oneshot_caller.resolve_oneshot_caller(None, environ={}) == "cli"


def test_terminal_launch_is_named_terminal(monkeypatch):
    _no_parent(monkeypatch)
    monkeypatch.setattr(oneshot_caller.sys.stdin, "isatty", lambda: True)

    assert oneshot_caller.resolve_oneshot_caller(None, environ={}) == "terminal"


def test_callers_are_one_line_and_bounded():
    tag = oneshot_caller.clean_caller_tag("  script:\n\trelay.py  " + "x" * 400)

    assert tag is not None
    assert tag.startswith("script: relay.py")
    assert len(tag) == oneshot_caller.MAX_CALLER_CHARS
    assert "\n" not in tag


def test_only_a_oneshot_row_records_a_caller(monkeypatch):
    monkeypatch.setattr(oneshot_caller, "resolve_oneshot_caller", lambda *a, **k: "script:relay.py")

    assert oneshot_caller.session_row_caller("oneshot") == "script:relay.py"
    for source in ("cli", "local", "cron", "kanban", "discord", "subagent", None):
        assert oneshot_caller.session_row_caller(source) is None
