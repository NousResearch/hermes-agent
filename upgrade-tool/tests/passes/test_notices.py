"""Catalogue-owned wording and read-only notice callbacks, independent of step execution."""

import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Notice, Reporter, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.lib.rowid import RowId
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.api import Binding, NoticePredicate, Pass, Slot, Variant
from hermes_upgrade.passes.machine import Machine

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
    # A synthetic catalogue replaces both generated notice tables, not just the rows.
    monkeypatch.setattr(plan, "NOTICE_TRIGGERS", {})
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
    assert [m for _, m in notice.entries(Mock())] == ["Kept b{x} here.", "Kept x'61' here.", "Kept a here."]
    # Any other value is never shown, and costs neither the notice nor the pair.
    ids[:] = ["secret", RowId("secret"), SessionId(object())]
    assert {m for _, m in notice.entries(Mock())} == {"Kept (its ID could not be shown) here."}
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


@pytest.mark.parametrize(('text', 'declared', 'values', 'expected'), [
    ('Stamp {stamp}.', ('stamp',), {'stamp': 42}, 'Stamp 42.'),
    ('{stamp} / {count} / {stamp}; {{literal}} {literal braces}.', ('stamp', 'count'),
     {'stamp': 2, 'count': 7}, '2 / 7 / 2; {{literal}} {literal braces}.'),
    ('Stamp {stamp}.', ('stamp',), {'stamp': '42'}, 'exact integers'),
    ('Stamp {stamp}.', ('stamp',), {'stamp': True}, 'exact integers'),
    ('Stamp {stamp}.', ('stamp',), {}, 'names do not match'),
    ('Stamp {stamp}.', ('stamp',), {'stamp': 1, 'extra': 2}, 'names do not match'),
])
def test_notice_integer_values(tmp_path, toy, monkeypatch, text, declared, values, expected):
    injected = Machine.current()
    seen = []

    @contextmanager
    def opener(ctx, member, write, machine):
        seen.append(machine)
        yield None, None

    def integers(ctx):
        assert ctx.machine is injected
        assert seen and all(machine is injected for machine in seen)
        return json.loads(ctx.home.read_text('input'))

    toy.BINDING = replace(toy.BINDING, open_work=opener, machine=injected)
    monkeypatch.setitem(plan.NOTICES, ID, (*plan.NOTICES[ID][:-1], text))
    toy.NOTICES = {ID: NoticePredicate(integer_names=declared, integers=integers)}
    compiled = registry._build()
    (tmp_path / 'input').write_text(json.dumps(values), encoding='utf-8')
    install = discover(tmp_path)
    t = '0.22.1'
    migration = Migration('0.22.2', t, compiled.complete_steps(t), notices=compiled.notices(t))
    if expected in ('exact integers', 'names do not match'):
        with pytest.raises(MigrationRolledBackError, match=expected):
            run(install, [migration], reporter=Mock(spec=Reporter), evidence=detect(install))
    else:
        report = run(install, [migration], reporter=Mock(spec=Reporter), evidence=detect(install))
        assert [o.message for o in report.owed] == [expected]


@pytest.mark.parametrize('declared', [(), ('stamp', 'extra')])
def test_notice_names_must_match_at_registration(toy, monkeypatch, declared):
    monkeypatch.setitem(plan.NOTICES, ID, (*plan.NOTICES[ID][:-1], 'Stamp {stamp}.'))
    toy.NOTICES = {ID: NoticePredicate(integer_names=declared, integers=lambda _: None)}
    with pytest.raises(UpgradeError, match='declared notice integer names'):
        registry._build()


@pytest.mark.parametrize("invalid, error", [
    ({"unknown": None}, "unknown notice"),
    ({"other-notice": None}, "belongs to other"),
    ({ID: Notice(ID, "root", "(a)", "custom text", lambda _: True)}, "predicate only"),
])
def test_reject_invalid_notice_exports(toy, invalid, error):
    toy.NOTICES = invalid
    with pytest.raises(UpgradeError, match=error):
        registry._build()


@pytest.mark.parametrize(('case', 'message'), [
    ('predicate-id', 'not declared save-result'),
    ('other-owner', 'belongs to other'),
    ('missing-id', 'missing binding result notice'),
    ('wrong-predicate', 'save-result notice cannot have a predicate'),
    ('orphan-trigger', 'invalid notice trigger: absent'),
    ('unknown-trigger', 'invalid notice trigger: toy-notice'),
])
def test_result_notice_trigger_contract(toy, monkeypatch, case, message):
    from dataclasses import replace

    from hermes_upgrade.passes.api import NoticePredicate

    selected = 'other-notice' if case == 'other-owner' else ID
    triggers = {} if case == 'predicate-id' else {selected: 'save-result'}
    if case == 'orphan-trigger':
        triggers = {'absent': 'save-result'}
    if case == 'unknown-trigger':
        triggers = {ID: 'unimplemented'}
    monkeypatch.setattr(plan, 'NOTICE_TRIGGERS', triggers, raising=False)
    if case in {'predicate-id', 'other-owner'}:
        toy.BINDING = replace(toy.BINDING, result_notice_ids=(selected,), save=lambda *args: None)
    if case == 'wrong-predicate':
        toy.NOTICES = {ID: NoticePredicate(applies=lambda h: True)}
    with pytest.raises(UpgradeError, match=message):
        registry._build()


def test_c58_defaults_to_fixed_text_predicate(toy, monkeypatch):
    from hermes_upgrade.passes.api import NoticePredicate

    id = 'config-below-supported-floor'
    row = ('C58', 'toy', '0.22.2', '0.22.1', '(a)', 'Catalogue-owned wording.')
    monkeypatch.setattr(plan, 'NOTICES', {id: row})
    monkeypatch.setattr(plan, 'NOTICE_TRIGGERS', {}, raising=False)
    toy.NOTICES = {id: NoticePredicate(applies=lambda h: True)}
    (notice,) = registry._build().notices('0.22.1')
    assert (notice.id, notice.message) == (id, row[-1])


@pytest.mark.parametrize('outcome', ['commit', 'hold', 'rollback', 'undeclared', 'wrong-target', 'integer'])
def test_save_result_notice(tmp_path, toy, monkeypatch, outcome):
    monkeypatch.setattr(plan, 'NOTICE_TRIGGERS', {ID: 'save-result'}, raising=False)
    integer_names = {ID: ('count',)} if outcome == 'integer' else {}
    rendered = TEXT if not integer_names else 'Count: 3.'
    if integer_names:
        monkeypatch.setitem(plan.NOTICES, ID, (*plan.NOTICES[ID][:-1], 'Count: {count}.'))

    (tmp_path / 'input').write_bytes(b'old')
    (tmp_path / 'second').write_bytes(b'old')
    (tmp_path / 'profiles/work').mkdir(parents=True)
    (tmp_path / 'profiles/work/input').write_bytes(b'old')
    (tmp_path / 'profiles/work/second').write_bytes(b'old')

    @contextmanager
    def opener(ctx, member, write, machine):
        yield member.home.read_bytes(member.key), None

    from hermes_upgrade.passes.api import Member

    def save(work, state, stopped):
        if work != b'old':
            return
        state.home.write_bytes(state.key, b'new')
        values = {'count': len(work)} if integer_names else {}
        state.notice('unknown' if outcome == 'undeclared' else ID, integers=values)
        state.notice(ID, integers=values)
        if outcome == 'hold':
            state.hold('damage', 'fixture held')
        if outcome == 'rollback':
            raise UpgradeError('fixture rolled back')

    toy.VARIANTS = (Variant('read', SPAN[0], lambda w, s: w == b'old', run=lambda w, s: None),)
    toy.BINDING = Binding(
        opener, save=save, result_notice_ids=(ID,), result_notice_integer_names=integer_names,
        members=lambda ctx: (Member(ctx.home, 'input'), Member(ctx.home, 'second')),
    )
    target = '0.22.3' if outcome == 'wrong-target' else '0.22.1'
    compiled = registry._build()
    assert compiled.notices(target) == ()
    if outcome != 'wrong-target':
        assert ID in compiled.notice_coverage(target)[0]
    install = discover(tmp_path)
    source = '0.22.1' if outcome == 'wrong-target' else '0.22.2'
    migration = Migration(source, target, compiled.complete_steps(target))
    reporter = Mock(spec=Reporter)

    def upgrade():
        return run(install, [migration], reporter=reporter, evidence=detect(install))

    if outcome in ('rollback', 'undeclared', 'wrong-target'):
        match = 'fixture rolled back' if outcome == 'rollback' else 'undeclared result notice'
        with pytest.raises(MigrationRolledBackError, match=match):
            upgrade()
        assert (tmp_path / 'input').read_bytes() == b'old'
        assert TEXT not in (tmp_path / '.upgrade/journal.jsonl').read_text()
    else:
        report = upgrade()
        assert (tmp_path / 'input').read_bytes() == b'new'
        expected = ['root', 'profile:work'] if outcome in {'commit', 'integer'} else []
        assert [o.home for o in report.owed if o.message == rendered] == expected
        assert [o.message for o in upgrade().owed] == []


def test_generated_notice_uses_exact_catalogue_values():
    assert plan.NOTICES["state-backfills-worker-prefix"] == (
        "S01", "worker-retag", "0.20.1", "0.22.2", "(b)",
        "Some worker conversations could not be distinguished from chats. "
        "Check the original board workspace.",
    )
