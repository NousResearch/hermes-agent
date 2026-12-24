"""Exercise the registration checker against actual scratch source modules."""

import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize(('source', 'reported'), [
    ('BINDING = 1\nBINDING = 2', True),
    ('if True:\n BINDING = 1', True),
    ('NOTICES = ()\nNOTICES += ()', True),
    ('HOLDS = ()\nHOLDS = (HOLDS, (1,))[1]', True),
    ('def install():\n global BINDING\n BINDING = 1\ninstall()', True),
    ("HOLDS = ()\nglobals()['HOLDS'] = ()", True),
    ('BINDING = 1\nfrom fixture import BINDING', True),
    ('BINDING = 1\nif __name__:\n BINDING = 2', True),
    ('BINDING = NOTICES = 1', True),
    ('(BINDING, other) = pair', True),
    ('NOTICES = {}\nNOTICES = {**NOTICES}', True),
    ('NOTICES = {}\nNOTICES["x"] = 1', True),
    ('BINDING = 1\nHOLDS: tuple = ()\nNOTICES = {}', False),
    ('DEVIATIONS = 1\nDEVIATIONS = 2', False),
    ('def fixture():\n NOTICES = {}\n return NOTICES', False),
    ('class Fixture:\n HOLDS = ()', False),
    ('def __getattr__(name):\n return {}', True),
    ('globals().update(NOTICES={})', True),
    ('vars()["NOTICES"] = {}', True),
    ('exec("HOLDS = ()")', True),
    ('eval("1")', True),  # Parsed as fixture syntax; never executed.
    ('setattr(sys.modules[__name__], "HOLDS", ())', True),
    ('sys.modules[__name__].BINDING = 1', True),
    ('sys.modules[__name__] = replacement', True),
    ('match subject:\n case {"x": value, **NOTICES}:\n  pass', True),
])
def test_checker_allows_only_plain_registration(tmp_path, source, reported):
    script = Path(__file__).absolute().parents[2] / 'docs/catalogue/check_passes.py'
    fixture = tmp_path / 'src/hermes_upgrade/passes/fixture.py'
    fixture.parent.mkdir(parents=True)
    fixture.write_text(source, encoding='utf-8')
    problems = []
    runpy.run_path(str(script))['check_registrations'](tmp_path, problems)
    assert bool(problems) is reported


@pytest.mark.parametrize(('declaration', 'reported'), [
    ("NOTICES = {'toy': NoticePredicate(integer_names=('stamp',), integers=read)}", False),
    ("NOTICES = {'toy': NoticePredicate(applies=read)}", True),
    ("NOTICES = {'toy': NoticePredicate(integer_names=('stamp', 'extra'), integers=read)}", True),
    ("NOTICES = {'toy': NoticePredicate(integer_names=('stamp',), applies=read)}", True),
    ("BINDING = Binding(opener, result_notice_ids=('toy',), "
     "result_notice_integer_names={'toy': ('stamp',)})", False),
    ("BINDING = Binding(opener, result_notice_ids=('toy',), "
     "result_notice_integer_names={'toy': ('extra',)})", True),
    ("BINDING = Binding(opener, result_notice_ids=('toy',))", True),
])
def test_checker_notice_integer_names(tmp_path, declaration, reported):
    script = Path(__file__).absolute().parents[2] / 'docs/catalogue/check_passes.py'
    directory = tmp_path / 'src/hermes_upgrade/passes'
    directory.mkdir(parents=True)
    (directory / 'plan.py').write_text("NOTICES = {'toy': ('audit', 'fixture', '', '', '', 'At {stamp}.')}")
    (directory / 'fixture.py').write_text(declaration)
    problems = []
    runpy.run_path(str(script))['check_registrations'](tmp_path, problems)
    assert bool(problems) is reported
