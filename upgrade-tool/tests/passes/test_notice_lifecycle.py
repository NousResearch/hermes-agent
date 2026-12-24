"""The two config notices on their generated rows, pair-start evidence, force evidence and notice ids.

The owner here is a stand-in for ``config-migration``: it has the registration shape the real
pass needs, on the real ``plan.NOTICES`` rows and ``plan.NOTICE_TRIGGERS``, with a toy conversion.
"""

import re
from contextlib import contextmanager
from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import txn
from hermes_upgrade.engine.api import Migration, Owed, Reporter, UpgradeError
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.lib.notice_text import template_names
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.api import (
    Binding,
    NoticeContext,
    NoticePredicate,
    Slot,
    Variant,
    forced_below_floor,
)

OWNER = 'config-migration'
C57 = 'config-browser-backend-off'
C58 = 'config-below-supported-floor'
CONFIG = 'config.yaml'
FLOOR = 33
SELECTOR = 'backend: off\n'
# Engine item H1: rows carry the notice id (predicate rows from the engine, result rows
# through the framework).
ENGINE_NOTICE_IDS = 'id' in {field.name for field in fields(Owed)}
PROPOSED = '`config.yaml` stamp {stamp} is older than the supported floor (33). Left for Hermes to migrate.'


def _stamp(text: str) -> int | None:
    found = re.search(r'^_config_version: (\d+)$', text, re.MULTILINE)
    return int(found[1]) if found else None


def _raw(home) -> str:
    return home.read_text(CONFIG) if home.is_file(CONFIG) else ''


@contextmanager
def _open(ctx, member, write, machine):
    yield {'text': _raw(member.home)}, {'removed': False}


def _withheld(work) -> bool:
    stamp = _stamp(work['text'])
    return stamp is not None and stamp < FLOOR


def _pending(work, state) -> bool:
    return not _withheld(work) and SELECTOR in work['text']


def _convert(work, state) -> None:
    work['text'] = work['text'].replace(SELECTOR, '')
    state.extra['removed'] = True


def _save(work, state, stopped) -> None:
    if state.extra['removed']:
        state.home.write_text(state.key, work['text'])
        state.notice(C57)


def below_supported_floor(ctx: NoticeContext) -> bool:
    stamp = _stamp(_raw(ctx.home))
    return stamp is not None and stamp < FLOOR and forced_below_floor(ctx, CONFIG)


def below_supported_floor_entries(ctx: NoticeContext):
    # ``applies`` receives only the home; the force evidence needs the context form.
    if below_supported_floor(ctx):
        yield CONFIG


def below_supported_floor_stamp(ctx: NoticeContext):
    return {'stamp': _stamp(_raw(ctx.home))} if below_supported_floor(ctx) else None


@pytest.fixture
def owner(monkeypatch):
    """Only the pass table and its slots are synthetic; both notice tables are the generated ones."""
    assert plan.NOTICES[C57][1] == plan.NOTICES[C58][1] == OWNER
    assert plan.NOTICE_TRIGGERS.get(C57) == 'save-result' and C58 not in plan.NOTICE_TRIGGERS
    assert plan.PASSES[OWNER].datum == CONFIG and plan.PASSES[OWNER].scope == 'each-home'
    module = SimpleNamespace(
        BINDING=Binding(_open, save=_save, result_notice_ids=(C57,)),
        VARIANTS=(Variant('convert', RELEASES[1], _pending, run=_convert),),
        NOTICES={C58: NoticePredicate(applies=lambda home: False)},
    )
    monkeypatch.setattr(plan, 'LOAD', {OWNER: lambda: module})
    monkeypatch.setattr(plan, 'PASSES', {OWNER: plan.PASSES[OWNER]})
    monkeypatch.setattr(plan, 'PLANS', {
        t: {OWNER: (Slot('convert', None, RELEASES[1]),)} for t in RELEASES[1:]
    })
    monkeypatch.setattr(registry, 'find_spec', lambda _: True)
    return module


def _home(tmp_path, root: str, work: str):
    (tmp_path / CONFIG).write_text(root, encoding='utf-8')
    (tmp_path / 'profiles/work').mkdir(parents=True)
    (tmp_path / 'profiles/work' / CONFIG).write_text(work, encoding='utf-8')
    return discover(tmp_path)


def _pair(compiled, target: str) -> Migration:
    source = RELEASES[RELEASES.index(target) - 1]
    return Migration(source, target, compiled.complete_steps(target), notices=compiled.notices(target))


def _ids(report) -> list[str | None]:
    return [getattr(entry, 'id', None) for entry in report.owed]


def _upgrade(install, migration, evidence=None):
    return run(install, [migration], reporter=Mock(spec=Reporter), evidence=evidence or detect(install))


def test_c57_is_a_save_result_of_the_owner_on_the_generated_row(tmp_path, owner):
    install = _home(tmp_path, f'_config_version: 51\n{SELECTOR}', '_config_version: 51\n')
    compiled = registry._build()
    target = RELEASES[-1]
    assert C57 in compiled.notice_coverage(target)[0]
    assert C57 not in {notice.id for notice in compiled.notices(target)}
    kind, text = plan.NOTICES[C57][-2:]
    report = _upgrade(install, _pair(compiled, target))
    assert [(o.home, o.kind, o.message) for o in report.owed] == [('root', kind, text)]
    assert _ids(report) == [C57 if ENGINE_NOTICE_IDS else None]
    assert (tmp_path / CONFIG).read_text() == '_config_version: 51\n'
    assert _upgrade(install, _pair(compiled, target)).owed == ()


def test_c57_is_not_reported_for_a_pair_that_does_not_commit(tmp_path, owner):
    def refuse(ctx):
        raise UpgradeError('fixture verification refused')

    owner.BINDING = replace(owner.BINDING, verify=refuse)
    original = f'_config_version: 51\n{SELECTOR}'
    install = _home(tmp_path, original, '_config_version: 51\n')
    with pytest.raises(MigrationRolledBackError, match='fixture verification refused'):
        _upgrade(install, _pair(registry._build(), RELEASES[-1]))
    assert (tmp_path / CONFIG).read_text() == original
    assert plan.NOTICES[C57][-1] not in (tmp_path / '.upgrade/journal.jsonl').read_text()


def test_owner_without_the_c57_declaration_does_not_load(owner):
    owner.BINDING = replace(owner.BINDING, result_notice_ids=())
    with pytest.raises(UpgradeError, match=f'{OWNER}: missing binding result notice {C57}'):
        registry._build()


def test_c57_cannot_be_exported_as_a_predicate(owner):
    owner.NOTICES = {C57: NoticePredicate(applies=lambda home: True)}
    with pytest.raises(UpgradeError, match='save-result notice cannot have a predicate'):
        registry._build()


def test_c57_queued_outside_its_span_fails_the_pair(tmp_path, owner):
    original = f'_config_version: 33\n{SELECTOR}'
    install = _home(tmp_path, original, '_config_version: 33\n')
    before_span = RELEASES[RELEASES.index(plan.NOTICES[C57][2]) - 1]
    with pytest.raises(MigrationRolledBackError, match='undeclared result notice'):
        _upgrade(install, _pair(registry._build(), before_span))
    assert (tmp_path / CONFIG).read_text() == original


@pytest.mark.parametrize('wording', ['catalogue', 'proposal'])
@pytest.mark.parametrize('forced', [True, False])
def test_c58_reports_a_forced_home_and_leaves_its_config(tmp_path, owner, monkeypatch, wording, forced):
    if wording == 'proposal':
        monkeypatch.setitem(plan.NOTICES, C58, (*plan.NOTICES[C58][:-1], PROPOSED))
    kind, text = plan.NOTICES[C58][-2:]
    if template_names(text):
        assert template_names(text) == {'stamp'}
        owner.NOTICES = {C58: NoticePredicate(integer_names=('stamp',), integers=below_supported_floor_stamp)}
        text = text.replace('{stamp}', '31')
    else:
        owner.NOTICES = {C58: NoticePredicate(entries=below_supported_floor_entries)}
    old = f'_config_version: 31\n{SELECTOR}'
    install = _home(tmp_path, f'_config_version: 51\n{SELECTOR}', old)
    evidence = detect(install, force_older_data=forced)
    assert evidence.below_floor == (('profile:work', CONFIG),) and evidence.allowed is forced
    compiled = registry._build()
    target = RELEASES[-1]
    report = _upgrade(install, _pair(compiled, target), evidence)
    c57 = ('root', plan.NOTICES[C57][-2], plan.NOTICES[C57][-1])
    expected = [c57, ('profile:work', kind, text)] if forced else [c57]
    assert [(o.home, o.kind, o.message) for o in report.owed] == expected
    assert _ids(report) == ([C57, C58][:len(expected)] if ENGINE_NOTICE_IDS else [None] * len(expected))
    assert (tmp_path / 'profiles/work' / CONFIG).read_text() == old
    assert (tmp_path / CONFIG).read_text() == '_config_version: 51\n'


def test_c58_integer_form_needs_the_placeholder_in_its_row(owner, monkeypatch):
    monkeypatch.setitem(plan.NOTICES, C58, (*plan.NOTICES[C58][:-1], 'Fixed wording.'))
    owner.NOTICES = {C58: NoticePredicate(integer_names=('stamp',), integers=below_supported_floor_stamp)}
    with pytest.raises(UpgradeError, match='declared notice integer names do not match'):
        registry._build()
    monkeypatch.setitem(plan.NOTICES, C58, (*plan.NOTICES[C58][:-1], PROPOSED))
    owner.NOTICES = {C58: NoticePredicate(entries=below_supported_floor_entries)}
    with pytest.raises(UpgradeError, match='declared notice integer names do not match'):
        registry._build()


@pytest.mark.parametrize('evidence', [
    SimpleNamespace(),
    SimpleNamespace(below_floor=(('root', CONFIG),)),
    SimpleNamespace(below_floor=(('root', CONFIG),), allowed=False),
    SimpleNamespace(below_floor=(('root', CONFIG),), allowed=1),
    SimpleNamespace(below_floor=[('root', CONFIG)], allowed=True),
    SimpleNamespace(below_floor=(('profile:work', CONFIG), ('root', 'state.db')), allowed=True),
])
def test_force_is_never_inferred(evidence):
    ctx = SimpleNamespace(evidence=evidence, home=SimpleNamespace(id='root'))
    assert forced_below_floor(ctx, CONFIG) is False
    proven = SimpleNamespace(below_floor=(('root', CONFIG),), allowed=True)
    assert forced_below_floor(SimpleNamespace(evidence=proven, home=ctx.home), CONFIG) is True


def test_save_result_notice_carries_its_id_when_the_engine_accepts_one(tmp_path, owner, monkeypatch):
    seen = []

    def owe(self, kind, message, *, id=None):
        seen.append((self.home.id, kind, id))
        self.owed.append(Owed(f'{self.source}__{self.target}', self.home.id, kind, message))

    def save(work, state, stopped):
        _save(work, state, stopped)
        if state.home.id != 'root':
            state.hold('fixture-damage', 'fixture held')

    monkeypatch.setattr(txn.Context, 'owe', owe)
    owner.BINDING = replace(owner.BINDING, save=save)
    install = _home(tmp_path, f'_config_version: 51\n{SELECTOR}', f'_config_version: 51\n{SELECTOR}')
    report = _upgrade(install, _pair(registry._build(), RELEASES[-1]))
    # A held member publishes no result notice; its damage row carries no notice id.
    assert seen == [('root', plan.NOTICES[C57][-2], C57), ('profile:work', 'damaged', None)]
    assert [o.home for o in report.owed if o.message == plan.NOTICES[C57][-1]] == ['root']


def test_save_result_notice_on_an_engine_without_ids(tmp_path, owner, monkeypatch):
    calls = []
    original = txn.Context.owe

    def owe(self, kind, message):
        calls.append(kind)
        original(self, kind, message)

    monkeypatch.setattr(txn.Context, 'owe', owe)
    install = _home(tmp_path, f'_config_version: 51\n{SELECTOR}', '_config_version: 51\n')
    report = _upgrade(install, _pair(registry._build(), RELEASES[-1]))
    assert calls == [plan.NOTICES[C57][-2]] and len(report.owed) == 1


def _stamp_over(owner):
    """A step that stamps over the evidence, and a predicate for each side of it."""
    seen = {}

    def advance(work, state):
        work['text'] = work['text'].replace('_config_version: 51', '_config_version: 57')
        state.extra['removed'] = True

    def save(work, state, stopped):
        state.home.write_text(state.key, work['text'])
        views = (state.home, state.home.before(), state.ctx.before().home)
        seen.setdefault('step', []).append(tuple(_stamp(_raw(view)) for view in views))

    def integers(ctx: NoticeContext):
        start = ctx.before()
        assert start.machine is ctx.machine and start.target == ctx.target
        assert [home.id for home in start.homes] == [home.id for home in ctx.homes]
        assert start.root.id == 'root' and start.home.id == ctx.home.id
        seen.setdefault('notice', []).append((ctx.home.id, _stamp(_raw(ctx.home)), _stamp(_raw(start.home))))
        if seen.get('write'):
            start.home.write_text(CONFIG, 'changed')
        stored = _stamp(_raw(start.home))
        return {'stamp': stored} if stored == 51 else None

    owner.VARIANTS = (Variant('convert', RELEASES[1], lambda w, s: '_config_version: 51' in w['text'],
                              run=advance),)
    owner.BINDING = Binding(_open, save=save)
    owner.NOTICES = {C58: NoticePredicate(integer_names=('stamp',), integers=integers)}
    return seen


@pytest.fixture
def pair_start(monkeypatch):
    """The engine's ``HomeView.before``; where it has none, a read-only view of the originals."""
    if not hasattr(View, 'before'):
        monkeypatch.setattr(View, 'before', lambda self: View(self.home, self.work), raising=False)


def test_predicate_reads_what_was_stored_before_the_pair(tmp_path, owner, monkeypatch, pair_start):
    monkeypatch.setitem(plan.NOTICES, C58, (*plan.NOTICES[C58][:-1], PROPOSED))
    monkeypatch.setattr(plan, 'NOTICE_TRIGGERS', {})
    seen = _stamp_over(owner)
    install = _home(tmp_path, '_config_version: 51\n', '_config_version: 57\n')
    report = _upgrade(install, _pair(registry._build(), RELEASES[-1]))
    assert seen['step'] == [(57, 51, 51)]
    assert seen['notice'] == [('root', 57, 51), ('profile:work', 57, 57)]
    assert [(o.home, o.message) for o in report.owed] == [('root', PROPOSED.replace('{stamp}', '51'))]
    assert (tmp_path / CONFIG).read_text() == '_config_version: 57\n'


def test_pair_start_view_is_read_only(tmp_path, owner, monkeypatch, pair_start):
    monkeypatch.setitem(plan.NOTICES, C58, (*plan.NOTICES[C58][:-1], PROPOSED))
    monkeypatch.setattr(plan, 'NOTICE_TRIGGERS', {})
    seen = _stamp_over(owner)
    seen['write'] = True
    install = _home(tmp_path, '_config_version: 51\n', '_config_version: 57\n')
    with pytest.raises(MigrationRolledBackError, match='Notice predicates are read-only'):
        _upgrade(install, _pair(registry._build(), RELEASES[-1]))
    assert (tmp_path / CONFIG).read_text() == '_config_version: 51\n'


def test_post_step_view_is_never_substituted_for_the_pair_start(tmp_path, owner, monkeypatch):
    if hasattr(View, 'before'):
        pytest.skip('this engine has pair-start views')
    monkeypatch.setitem(plan.NOTICES, C58, (*plan.NOTICES[C58][:-1], PROPOSED))
    monkeypatch.setattr(plan, 'NOTICE_TRIGGERS', {})
    _stamp_over(owner)
    install = _home(tmp_path, '_config_version: 57\n', '_config_version: 57\n')
    with pytest.raises(MigrationRolledBackError, match='pair-start view requires HomeView'):
        _upgrade(install, _pair(registry._build(), RELEASES[-1]))
