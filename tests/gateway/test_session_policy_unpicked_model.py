"""A client that picks no model still writes a policy that restore must accept.

The ACP client sends no ``model`` on create and picks the route per turn, so the frozen policy
carries ``model=None`` (``picked_route`` records only explicit picks). ``build_policy`` accepted
that, but ``restore_policy`` refused it as ``invalid policy``, surfaced as ``storage_unavailable``:
the session could never be restored, so its transcript was dropped on every reconnect.
"""
import pytest


def _cfg():
    return {'platform_toolsets': {'acp': [], 'cli': []}}


def test_acp_policy_without_model_round_trips(tmp_path):
    from dataclasses import asdict

    from gateway.session_policy import build_policy, restore_policy

    policy = build_policy({'source': 'acp', 'cwd': str(tmp_path)}, _cfg())
    assert policy.model is None

    restored = restore_policy(asdict(policy))
    assert restored == policy
    assert restored.model is None and restored.source == 'acp'


def test_cli_policy_without_model_round_trips(tmp_path):
    from dataclasses import asdict

    from gateway.session_policy import build_policy, restore_policy

    policy = build_policy({'cwd': str(tmp_path)}, _cfg())
    assert policy.model is None

    assert restore_policy(asdict(policy)) == policy


@pytest.mark.parametrize('blank', ['', '   '])
def test_blank_model_is_refused_on_both_sides(tmp_path, blank):
    from dataclasses import asdict

    from gateway.session_policy import build_policy, restore_policy
    from hermes_state_runtime import RuntimeStoreError

    with pytest.raises(RuntimeStoreError, match='invalid_params'):
        build_policy({'cwd': str(tmp_path), 'model': blank}, _cfg())

    policy = build_policy({'cwd': str(tmp_path)}, _cfg())
    with pytest.raises(RuntimeStoreError, match='storage_unavailable'):
        restore_policy({**asdict(policy), 'model': blank})


def test_restore_refuses_a_non_string_model(tmp_path):
    from dataclasses import asdict

    from gateway.session_policy import build_policy, restore_policy
    from hermes_state_runtime import RuntimeStoreError

    policy = build_policy({'cwd': str(tmp_path)}, _cfg())
    with pytest.raises(RuntimeStoreError, match='storage_unavailable'):
        restore_policy({**asdict(policy), 'model': 7})
