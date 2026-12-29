"""Skill guidance is configurable without changing discovery or tool access."""
import pytest

from agent import oneshot_footprint, prompt_builder as pb


@pytest.mark.parametrize('skills', [None, [], {}, {'loading_policy': 'typo'}, {'loading_policy': []}])
def test_invalid_policy_is_eager(monkeypatch, skills):
    monkeypatch.setattr(pb, '_config_readonly', lambda _: {'skills': skills})
    assert pb._skill_loading_policy() == 'eager'


@pytest.mark.parametrize('policy, marker', [
    ('selective', 'materially improves'),
    ('eager', 'even partially relevant'),
])
def test_real_config(tmp_path, monkeypatch, policy, marker):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(oneshot_footprint, 'is_single_query_session', lambda: False)
    (tmp_path / 'config.yaml').write_text(f'skills:\n  loading_policy: {policy}\n')
    folder = tmp_path / 'skills' / 'sample'
    folder.mkdir(parents=True)
    (folder / 'SKILL.md').write_text('---\nname: sample\ndescription: Sample workflow\n---\nSteps')
    assert marker in pb.build_skills_system_prompt(skills_dir_override=folder.parent)


def test_policy_is_part_of_prompt_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(oneshot_footprint, 'is_single_query_session', lambda: False)
    folder = tmp_path / 'example'
    folder.mkdir()
    (folder / 'SKILL.md').write_text('---\nname: example\ndescription: Example workflow\n---\nSteps')
    config = {'skills': {}}
    monkeypatch.setattr(pb, '_config_readonly', lambda _: config)

    def render(policy):
        config['skills']['loading_policy'] = policy
        return pb._build_skills_system_prompt_inner(tmp_path, [], None, None, None)

    eager = render('eager')
    assert 'even partially relevant' in eager
    assert 'Only proceed without' in eager
    prompt = render('selective')
    assert 'explicit exclusions' in prompt and 'Only proceed without' not in prompt
    assert 'even partially relevant' not in prompt
    assert 'mandatory workflows' in prompt and 'skill_manage' in prompt
    assert 'example: Example workflow' in prompt
    assert render('eager') == eager
    monkeypatch.setattr(oneshot_footprint, 'is_single_query_session', lambda: True)
    assert render('selective') == render('eager') != eager
