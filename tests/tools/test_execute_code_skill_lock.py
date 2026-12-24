import json

import pytest


@pytest.fixture
def locked_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    skill = home / 'skills' / 'locked'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('original', encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(home))
    from tools.skill_usage import set_locked
    assert set_locked('locked', True)
    return home


def test_execute_code_refuses_write_to_locked_skill(locked_home, monkeypatch):
    import approval.gate
    import tools.code_execution_tool as execution
    import tools.code_kernel
    import tools.terminal_tool

    monkeypatch.setattr(tools.terminal_tool, '_get_env_config', lambda: {'env_type': 'local'})
    monkeypatch.setattr(tools.terminal_tool, '_docker_has_host_access', lambda config: False)
    monkeypatch.setattr(approval.gate, 'check_execute_code_guard', lambda *a, **kw: {'approved': True})
    monkeypatch.setattr(execution, '_child_cwd_ladder', lambda *a, **kw: (str(locked_home), ''))
    monkeypatch.setattr(tools.code_kernel, 'execute_in_session_kernel', lambda *a, **kw: 'EXECUTED')
    target = (locked_home / 'skills' / 'locked' / 'SKILL.md').as_posix()
    result = execution.execute_code(f"open('{target}', 'w').write('changed')")
    assert 'locked' in json.loads(result)['error']
    assert (locked_home / 'skills' / 'locked' / 'SKILL.md').read_text(encoding='utf-8-sig') == 'original'


def test_code_guard_does_not_match_partial_skill_directory(locked_home):
    from tools.skill_lock import code_refusal
    unrelated = (locked_home / 'skills' / 'locked-other' / 'out.txt').as_posix()
    assert code_refusal(f"open('{unrelated}', 'w').write('x')") is None
    assert code_refusal(f"print(open('{unrelated}', encoding='utf-8-sig').read())") is None
    other = (locked_home / 'project-skills' / 'locked' / 'out.txt').as_posix()
    assert code_refusal(f"open('{other}', 'w').write('x')") is None


def test_code_guard_handles_reads_unlocked_and_unreadable(locked_home):
    from tools.skill_lock import code_refusal
    from tools.skill_usage import set_locked
    target = (locked_home / 'skills' / 'locked' / 'SKILL.md').as_posix()
    write = f"open('{target}', 'w').write('x')"
    assert code_refusal(write)
    assert code_refusal(f"print(open('{target}', encoding='utf-8-sig').read())") is None
    (locked_home / 'skills' / '.usage.json').write_text('{', encoding='utf-8')
    assert 'cannot be read' in code_refusal(write)
    (locked_home / 'skills' / '.usage.json').write_text('{}', encoding='utf-8')
    assert set_locked('locked', False)
    assert code_refusal(write) is None
