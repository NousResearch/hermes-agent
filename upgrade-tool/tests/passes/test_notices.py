"""Catalogue-owned wording and read-only notice callbacks, independent of step execution."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Notice, Reporter, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.lib.rowid import RowId
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.api import Binding, Pass, Slot, Variant

SPAN = ("0.22.0", "0.22.2", "0.22.1", "0.22.3")
ID = "toy-notice"
TEXT = "The original record was retained. Check its settings."


@pytest.fixture
def toy(monkeypatch):
    @contextmanager
    def opener(ctx, member, write, machine):
        yield None, None

    module = SimpleNamespace(BINDING=Binding(opener), VARIANTS=(
        Variant("read", SPAN[0], lambda w, s: False, run=lambda w, s: None),
    ))
    monkeypatch.setattr(plan, "LOAD", {"toy": lambda: module})
    monkeypatch.setattr(plan, "PASSES", {"toy": Pass("toy", "each-home", "file tree", "fixed", "input")})
    monkeypatch.setattr(plan, "PLANS", {
        t: {} if t == "0.22.2" else {"toy": (Slot("read", None, SPAN[0]),)} for t in SPAN
    })
    monkeypatch.setattr(plan, "NOTICES", {
        ID: ("A01", "toy", "0.22.2", "0.22.1", "(a)", TEXT),
        "other-notice": ("A02", "other", "0.22.2", "0.22.1", "(b)", TEXT),
    }, raising=False)
    monkeypatch.setattr(registry, "find_spec", lambda _: True)
    return module


def test_catalogue_notice_reports_even_if_member_step_skips(tmp_path, toy):
    from hermes_upgrade.passes.api import NoticePredicate

    def entries(ctx):
        if ctx.home.is_file("input"):
            yield "input"
            yield "input"

    toy.NOTICES = {ID: NoticePredicate(entries=entries)}
    compiled = registry._build()
    assert [len(compiled.notices(t)) for t in SPAN] == [0, 1, 1, 0]
    assert compiled.notice_coverage("0.22.1") == ((ID,), ("other-notice",))
    (tmp_path / "input").touch()
    install = discover(tmp_path)
    reporter = Mock(spec=Reporter)
    t = "0.22.1"
    migration = Migration("0.22.2", t, compiled.complete_steps(t), notices=compiled.notices(t))
    report = run(install, [migration], reporter=reporter, evidence=detect(install))
    assert reporter.step_finished.call_args.kwargs["skipped"]
    assert [(o.home, o.kind, o.message) for o in report.owed] == [("root", "(a)", TEXT)]


def test_only_one_notice_names_a_session_and_only_by_a_typed_id():
    from hermes_upgrade.passes.api import SESSION_ID_NOTICE, NoticePredicate, SessionId

    text = "Kept {session_id} here."
    ids = [SessionId("b{x}"), SessionId(b"a"), SessionId("a"), SessionId("a")]
    named = NoticePredicate(entries=lambda ctx: ids, names_session=True)
    notice = named.bind(SESSION_ID_NOTICE, "root", "(b)", text)
    assert [m for _, m in notice.entries(None)] == ["Kept b{x} here.", "Kept x'61' here.", "Kept a here."]
    # Any other value is never shown, and costs neither the notice nor the pair.
    ids[:] = ["secret", RowId("secret"), SessionId(object())]
    assert {m for _, m in notice.entries(None)} == {"Kept (its ID could not be shown) here."}
    with pytest.raises(ValueError, match="only gateway-lane-title"):
        named.bind(ID, "root", "(b)", text)
    for wrong in ("No name.", "{session_id} {session_id}"):
        with pytest.raises(ValueError, match="belongs once"):
            named.bind(SESSION_ID_NOTICE, "root", "(b)", wrong)
    with pytest.raises(ValueError, match="belongs once"):
        NoticePredicate(entries=lambda ctx: ids).bind(SESSION_ID_NOTICE, "root", "(b)", text)
    with pytest.raises(ValueError, match="entries only"):
        NoticePredicate(applies=lambda h: True, names_session=True)


def test_simple_notice_and_missing_pass(toy):
    from hermes_upgrade.passes.api import NoticePredicate

    toy.NOTICES = {ID: NoticePredicate(applies=lambda h: h.is_root)}
    (notice,) = registry._build().notices("0.22.1")
    assert notice.id == ID and notice.message == TEXT and notice.entries is None
    toy.VARIANTS = ()
    compiled = registry._build()
    assert compiled.notices("0.22.1") == ()
    assert compiled.notice_coverage("0.22.1") == ((ID,), ("other-notice",))


@pytest.mark.parametrize("invalid, error", [
    ({"unknown": None}, "unknown notice"),
    ({"other-notice": None}, "belongs to other"),
    ({ID: Notice(ID, "root", "(a)", "custom text", lambda _: True)}, "predicate only"),
])
def test_reject_invalid_notice_exports(toy, invalid, error):
    toy.NOTICES = invalid
    with pytest.raises(UpgradeError, match=error):
        registry._build()


def test_generated_notice_uses_exact_catalogue_values():
    assert plan.NOTICES["state-backfills-worker-prefix"] == (
        "S01", "worker-retag", "0.20.1", "0.22.2", "(b)",
        "Some worker conversations could not be distinguished from chats. "
        "Check the original board workspace.",
    )
