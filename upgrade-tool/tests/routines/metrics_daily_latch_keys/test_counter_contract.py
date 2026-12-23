import json

import pytest

from hermes_upgrade.routines.metrics_daily_latch_keys.eligibility import old_base


def admitted(metric, **dims):
    suffix = json.dumps(dims, sort_keys=True, separators=(',', ':'))
    return old_base('daily_once:hermes.' + metric + ':' + suffix, '1.0.2')


def test_extension_shapes_and_cross_field_rules():
    name = 'extension.install.count'
    old = dict(kind='plugin', name='custom', outcome='failed', source='local')
    assert admitted(name, **old)
    assert admitted(name, **old, failure_class='git_missing', registry='none')
    assert not admitted(name, **old, failure_class='git_missing')
    assert not admitted(name, **old, failure_class='git_missing', registry='github')
    assert not admitted(name, **old, failure_class='ambiguous', registry='none')
    assert not admitted(name, **old, failure_class='none', registry='none')
    old['outcome'] = 'success'
    assert not admitted(name, **old, failure_class='git_missing', registry='none')
    assert admitted(name, **old, failure_class='none', registry='none')


def test_model_route_legacy_identifier_bounds():
    route = dict(provider='p' * 64, model='a@b/' * 64)
    assert admitted('model_route.count', **route)
    for key in route:
        assert not admitted('model_route.count', **(route | {key: route[key] + 'a'}))
    assert not admitted('model_route.count', provider='Local', model='a')


def test_tool_call_not_arbitrary_v2_subsets():
    dims = dict(approval_outcome='approved', outcome='success', tool_category='browser')
    assert admitted('tool_call.count', **dims)
    assert not admitted('tool_call.count', **dims, retry_count_bucket='0')
    assert admitted('tool_call.count', **dims, retry_count_bucket='0', latency_bucket='lt_100ms')


def test_task_finished_v2_and_current_are_disjoint():
    common = dict(entrypoint='interactive', execution_surface='cli', end_reason='completed',
                  outcome='success', termination='none')
    current = dict(failure_class='none', platform='none')
    previous = dict(duration_bucket='lt_1s', model_call_count_bucket='1', retry_count_bucket='0',
                    tool_call_count_bucket='0')
    assert admitted('task_run.finished', **common, **current)
    assert admitted('task_run.finished', **common, **previous)
    assert not admitted('task_run.finished', **common)
    assert not admitted('task_run.finished', **common, **current, **previous)


def test_public_catalogs_only():
    assert admitted('slash_command.count', command='help', execution_surface='cli')
    assert not admitted('slash_command.count', command='my_private_command', execution_surface='cli')
    task = dict(entrypoint='interactive', execution_surface='cli')
    assert admitted('task_run.started', platform='feishu', **task)
    assert not admitted('task_run.started', platform='api_server', **task)
    assert not admitted('task_run.started', platform='my_private_adapter', **task)
    skill = dict(post_patch_state='no_new_patch', provenance='installed', reuse_state='reused',
                 use_count_bucket='1')
    assert admitted('skill.load.count', **skill)  # legacy
    assert admitted('skill.load.count', **skill, skill_name='pdf')
    assert not admitted('skill.load.count', **skill, skill_name='my_private_skill')


@pytest.mark.parametrize('target', ['1.0.0', '1.0.1', '1.0.2'])
def test_target_specific_desktop_and_plugin_catalogs(target):
    later = target != '1.0.0'
    for event in ('hidden', 'shown', 'tooltip_shown'):
        action = 'daily_once:hermes.desktop.action_use:{"action":"ia.messaging_filter.' + event
        assert old_base(action + '","count_bucket":"1","via":"click"}', target) is later
        dislike = 'daily_once:hermes.desktop.dislike:{"direction":"none","setting":"x",'
        target_id = '"signal":"rage_click","target":"ia.messaging_filter.' + event + '"}'
        assert old_base(dislike + target_id, target) is later
    for plugin in ('dispatch', 'proof-finder'):
        key = 'daily_once:hermes.extension.install.count:{"kind":"plugin","name":"' + plugin
        assert old_base(key + '","outcome":"success","source":"catalog"}', target) is later
