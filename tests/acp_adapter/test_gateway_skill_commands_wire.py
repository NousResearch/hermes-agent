"""A real editor (``hermes acp`` over stdio) against a real gateway: the session's skills, a trusted
project's own included, are in the editor's slash menu, and a typed ``/skill text`` reaches the model
as the loaded skill."""
import json

import pytest

from tests.acp_adapter.test_gateway_sessions import editor
from tests.waiting import async_wait_until

PROJECT_BODY = "PROJECT_PROBE_SKILL_BODY: answer in exactly three words."


def _skill(root, name, body):
    (root / name).mkdir(parents=True)
    (root / name / 'SKILL.md').write_text(f'---\nname: {name}\ndescription: {name} fixture\n---\n{body}\n')


def _command_lists(acp, sid):
    return [[c['name'] for c in frame['params']['update']['availableCommands']] for frame in acp.frames
            if frame.get('method') == 'session/update' and frame['params'].get('sessionId') == sid
            and frame['params']['update'].get('sessionUpdate') == 'available_commands_update']


@pytest.mark.platforms('linux')
@pytest.mark.asyncio
async def test_editor_offers_and_runs_the_sessions_skills(daemon, tmp_path, model_peer):
    home = daemon[0]
    repo = tmp_path / 'repo'
    (repo / '.git').mkdir(parents=True)
    _skill(home / 'skills', 'profile-probe', 'PROFILE_PROBE_SKILL_BODY')
    _skill(home / 'skills', 'status', 'A skill named like a built-in never replaces it')
    # A quick command runs before a same-named skill, so that skill is never offered or expanded.
    _skill(home / 'skills', 'quick-probe', 'QUICK_PROBE_SKILL_BODY')
    _skill(repo / '.hermes' / 'skills', 'project-probe', PROJECT_BODY)
    config = json.loads((home / 'config.yaml').read_text())
    config['skills'] = {'trusted_project_dirs': [str(repo)]}
    config['quick_commands'] = {'quick-probe': {'type': 'exec', 'command': 'true'}}
    (home / 'config.yaml').write_text(json.dumps(config))
    async with editor(daemon, tmp_path) as acp:
        await acp.rpc('initialize', protocolVersion=1, clientCapabilities={})
        sid = (await acp.rpc('session/new', cwd=str(repo), mcpServers=[]))['result']['sessionId']
        await async_wait_until(lambda: any('project-probe' in names for names in _command_lists(acp, sid)), timeout=30)
        latest = _command_lists(acp, sid)[-1]
        assert {'help', 'model', 'status', 'profile-probe', 'project-probe'} <= set(latest), latest
        assert latest.count('status') == 1, latest
        assert 'quick-probe' not in latest, latest
        reply = await acp.rpc('session/prompt', sessionId=sid,
                              prompt=[{'type': 'text', 'text': '/project-probe greet the reviewer'}])
        assert reply.get('result', {}).get('stopReason') == 'end_turn', reply
    user = next(m for m in reversed(model_peer.requests[-1]['messages']) if m['role'] == 'user')
    text = json.dumps(user['content'])
    print('ACP_SKILL_WIRE=' + json.dumps({'commands': latest, 'user_message_head': text[:300]}))
    assert PROJECT_BODY in text, text
    assert 'greet the reviewer' in text, text
