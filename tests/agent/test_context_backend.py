"""Backend-native context discovery must never consult the caller's filesystem."""
from pathlib import Path

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations


def test_context_read_without_base64_uses_shell_fallback(monkeypatch, tmp_path):
    from agent.context_backend import BackendContextFiles

    path = tmp_path / 'AGENTS.md'
    path.write_text('shell without base64')
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    original_exec = ops._exec
    def without_base64(command, **kwargs):
        return original_exec(command.replace('base64 <&3', 'nonexistent-base64 <&3'), **kwargs)
    monkeypatch.setattr(ops, '_exec', without_base64)
    original = ops._has_command
    monkeypatch.setattr(ops, '_has_command', lambda name: False if name == 'base64' else original(name))
    assert BackendContextFiles(ops).read_context(path, tmp_path) == 'shell without base64'


def test_context_refuses_file_swapped_after_policy_check(monkeypatch, tmp_path):
    from agent import context_backend, file_safety

    project = tmp_path / 'project'
    project.mkdir()
    rule = project / 'AGENTS.md'
    rule.write_text('safe')
    secret = tmp_path / 'outside'
    secret.write_text('outside-secret')
    original = file_safety.get_read_block_error
    def swap_after_check(path, **kwargs):
        result = original(path, **kwargs)
        rule.unlink()
        rule.symlink_to(secret)
        return result
    monkeypatch.setattr(file_safety, 'get_read_block_error', swap_after_check)
    fs = context_backend.BackendContextFiles(ShellFileOperations(LocalEnvironment(cwd=str(project))))
    assert fs.read_context(rule, project) != 'outside-secret'


def test_backend_transport_failure_is_not_treated_as_missing():
    import pytest
    from types import SimpleNamespace
    from agent.context_backend import BackendContextFiles

    ops = SimpleNamespace(_exec=lambda *args, **kwargs: SimpleNamespace(
        cwd_error=None, exit_code=255, stdout='connection lost'))
    with pytest.raises(RuntimeError):
        BackendContextFiles(ops).exists('/workspace/AGENTS.md')


def test_manifest_does_not_access_backend_without_workspace_tools(monkeypatch):
    from types import SimpleNamespace
    from agent import context_backend, context_file_sources, prompt_builder

    monkeypatch.setattr('terminal_backends.workspace_paths._uses_container_paths', lambda task, **kwargs: True)
    calls = []
    monkeypatch.setattr(context_backend, 'filesystem_for_agent', lambda agent: calls.append(agent))
    agent = SimpleNamespace(_current_task_id='task', valid_tool_names=set())
    context_file_sources.context_file_sources_for_agent(agent)
    assert calls == []


def test_context_discovery_uses_common_agent_filesystem(monkeypatch):
    from types import SimpleNamespace
    from agent import context_backend, filesystem
    from tools.builtin.files import tool as file_tools
    fs = object()
    agent = SimpleNamespace(_current_task_id='task')
    monkeypatch.setattr(filesystem, 'agent_filesystem', lambda subject: fs if subject is agent else None)
    monkeypatch.setattr(file_tools, '_resolve_base_dir', lambda task_id: '/workspace')
    assert context_backend.filesystem_for_agent(agent) == (fs, '/workspace')


def test_discovers_in_backend_and_refuses_symlink_escape(tmp_path):
    from agent.context_backend import discover_backend_files

    project = tmp_path / "project"
    project.mkdir()
    (project / "AGENTS.md").write_text("backend instructions")
    (tmp_path / "private").write_text("private secret")
    (project / "CLAUDE.md").symlink_to(tmp_path / "private")
    env = LocalEnvironment(cwd=str(project))
    results = discover_backend_files(env, str(project))
    assert ("agents_md", "AGENTS.md", Path(project / "AGENTS.md"), "backend instructions") in results
    assert all(content != "private secret" for _, _, _, content in results)


def test_backend_failure_is_logged_and_reported(monkeypatch, caplog):
    from types import SimpleNamespace
    from agent import context_backend, context_file_sources, prompt_builder

    monkeypatch.setattr('terminal_backends.workspace_paths._uses_container_paths', lambda task, **kwargs: True)
    def fail(agent):
        raise RuntimeError('backend unavailable')
    monkeypatch.setattr(context_backend, 'filesystem_for_agent', fail)
    result = context_file_sources.context_file_sources_for_agent(
        SimpleNamespace(_current_task_id='task', valid_tool_names={'terminal'}))
    assert result[0]['status'] == 'unreadable'
    assert any(record.exc_info and record.exc_info[0] is RuntimeError for record in caplog.records)


def test_backend_read_policy_does_not_resolve_target_on_host(monkeypatch, tmp_path):
    from agent.file_safety import get_read_block_error
    import terminal_backends.hosted_scope as scope

    target = tmp_path / 'link'
    target.symlink_to(tmp_path / '.env')
    monkeypatch.setattr(scope, 'sandbox_lexical_path', lambda path: None)
    assert get_read_block_error(str(target), path_is_resolved=True) is None
    assert get_read_block_error(str(target)) is not None


def test_backend_discovery_preserves_existing_selection(tmp_path):
    from agent.context_backend import discover_backend_files
    from agent.prompt_builder import discover_context_files

    project = tmp_path / 'project'
    project.mkdir()
    (project / 'AGENTS.override.md').write_text('')
    (project / 'AGENTS.md').write_text('project rules')
    (project / 'CLAUDE.md').write_text('lower priority')
    env = LocalEnvironment(cwd=str(project))
    assert discover_backend_files(env, str(project)) == discover_context_files(project)


def test_backend_discovery_does_not_require_python(tmp_path):
    from agent.context_backend import discover_backend_files

    project = tmp_path / 'project'
    project.mkdir()
    (project / 'AGENTS.md').write_text('shell-only backend')
    delegate = LocalEnvironment(cwd=str(project))

    class ShellOnly:
        def execute(self, command, **kwargs):
            assert 'python' not in command.lower()
            return delegate.execute(command, **kwargs)

    assert any(content == 'shell-only backend' for _, _, _, content in discover_backend_files(ShellOnly(), str(project)))


def test_backend_accepts_safe_in_project_symlink(tmp_path):
    from agent.context_backend import discover_backend_files

    project = tmp_path / 'project'
    project.mkdir()
    (project / 'rules.md').write_text('SAFE RULE')
    (project / 'AGENTS.md').symlink_to(project / 'rules.md')
    env = LocalEnvironment(cwd=str(project))
    assert any(content == 'SAFE RULE' for _, _, _, content in discover_backend_files(env, str(project)))


def test_backend_rejects_symlink_to_protected_project_credential(tmp_path):
    from agent.context_backend import discover_backend_files

    project = tmp_path / 'project'
    project.mkdir()
    private = project / '.env'
    private.write_text('PRIVATE')
    (project / 'AGENTS.md').symlink_to(private)
    env = LocalEnvironment(cwd=str(project))
    assert all('PRIVATE' not in (content or '') for _, _, _, content in discover_backend_files(env, str(project)))


def test_real_docker_environment_sees_container_only_instruction():
    from terminal_backends.docker import DockerEnvironment
    from agent.context_backend import discover_backend_files

    env = DockerEnvironment(image="hermes-agent-harness:latest", cwd="/workspace", task_id="context-discovery-smoke", network=False, persist_across_processes=False)
    try:
        result = env.execute("mkdir -p /workspace && printf 'container-only instruction' > /workspace/AGENTS.md", timeout=20)
        assert result["returncode"] == 0
        rows = discover_backend_files(env, "/workspace")
        assert any(content == "container-only instruction" for _, _, _, content in rows)
    finally:
        env.cleanup(force_remove=True)


def test_task_device_override_uses_backend_for_prompt_and_manifest(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import context_file_sources, system_prompt
    from terminal_backends import workspace_paths
    from tools.builtin.files import tool as file_tools

    host = tmp_path / 'host'
    host.mkdir()
    (host / 'AGENTS.md').write_text('HOST ONLY')
    backend = tmp_path / 'backend'
    backend.mkdir()
    (backend / 'AGENTS.md').write_text('BACKEND ONLY')
    monkeypatch.chdir(host)
    monkeypatch.setenv('TERMINAL_ENV', 'local')
    monkeypatch.setattr(workspace_paths, '_bound_env_type', lambda task: 'device' if task == 'device-task' else None)
    calls = []
    monkeypatch.setattr(file_tools, '_get_file_ops', lambda task: calls.append(task) or ShellFileOperations(LocalEnvironment(cwd=str(backend))))
    monkeypatch.setattr(file_tools, '_resolve_base_dir', lambda task: str(backend))
    agent = SimpleNamespace(skip_context_files=False, _current_task_id='device-task', platform='discord', valid_tool_names={'terminal'})
    result = ''.join(system_prompt._context_files_part(agent, None, True))
    sources = context_file_sources.context_file_sources_for_agent(agent)
    assert 'BACKEND ONLY' in result and 'HOST ONLY' not in result
    assert any(source['label'] == 'AGENTS.md' and str(backend) in source['path'] for source in sources)
    assert calls == ['device-task', 'device-task']


def test_active_local_task_overrides_ambient_remote_for_prompt_and_manifest(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import context_file_sources, system_prompt
    from terminal_backends import workspace_paths
    from tools import terminal_tool
    project = tmp_path / 'local'
    project.mkdir()
    (project / 'AGENTS.md').write_text('LOCAL RULE')
    monkeypatch.setenv('TERMINAL_ENV', 'docker')
    monkeypatch.setattr(workspace_paths, '_bound_env_type', lambda task: None)
    monkeypatch.setattr(terminal_tool, '_resolve_container_task_id', lambda task: task)
    monkeypatch.setitem(terminal_tool._active_environments, 'local-task', LocalEnvironment(cwd=str(project)))
    monkeypatch.setattr(system_prompt, 'resolve_context_cwd', lambda **kwargs: project)
    monkeypatch.setattr('agent.runtime_cwd.resolve_context_cwd', lambda **kwargs: project)
    agent = SimpleNamespace(skip_context_files=False, _current_task_id='local-task', platform='discord', valid_tool_names={'terminal'})
    assert 'LOCAL RULE' in ''.join(system_prompt._context_files_part(agent, None, True))
    assert any(source['label'] == 'AGENTS.md' and source['loaded']
               for source in context_file_sources.context_file_sources_for_agent(agent))


def test_backend_selection_failure_never_loads_host_context(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import system_prompt
    from tools.builtin.files import tool as file_tools
    (tmp_path / 'AGENTS.md').write_text('HOST ONLY')
    monkeypatch.chdir(tmp_path)
    def unavailable(*args):
        raise RuntimeError('backend lookup failed')
    monkeypatch.setattr('terminal_backends.workspace_paths._uses_container_paths', unavailable)
    monkeypatch.setattr(file_tools, '_get_file_ops', unavailable)
    agent = SimpleNamespace(skip_context_files=False, _current_task_id='task', platform='discord', valid_tool_names={'terminal'})
    assert 'HOST ONLY' not in ''.join(system_prompt._context_files_part(agent, None, True))


def test_scoped_backend_config_failure_never_loads_host_context(monkeypatch, tmp_path, caplog):
    from types import SimpleNamespace
    from agent import context_file_sources, system_prompt
    from tools.builtin.files import tool as file_tools
    from tools import terminal_tool
    (tmp_path / 'AGENTS.md').write_text('HOST ONLY')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('TERMINAL_ENV', 'local')
    monkeypatch.setattr('terminal_backends.workspace_paths._bound_env_type', lambda task: None)
    monkeypatch.setattr(terminal_tool, '_resolve_container_task_id', lambda task: task)
    def unavailable(*args, **kwargs):
        raise RuntimeError('scoped configuration unavailable')
    monkeypatch.setattr(terminal_tool, '_get_env_config', unavailable)
    monkeypatch.setattr(file_tools, '_get_file_ops', unavailable)
    agent = SimpleNamespace(skip_context_files=False, _current_task_id='unresolved-task', platform='discord', valid_tool_names={'terminal'})
    assert 'HOST ONLY' not in ''.join(system_prompt._context_files_part(agent, None, True))
    assert not any(source['label'] == 'AGENTS.md' for source in context_file_sources.context_file_sources_for_agent(agent))
    assert any('Task backend resolution failed' in record.message and record.exc_info for record in caplog.records)


def test_hosted_scope_without_task_does_not_load_host_context(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import context_file_sources, system_prompt
    (tmp_path / 'AGENTS.md').write_text('HOST ONLY')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('TERMINAL_ENV', 'local')
    monkeypatch.setattr('terminal_backends.hosted_scope.hosted_scope', lambda: object())
    agent = SimpleNamespace(skip_context_files=False, _current_task_id=None, platform='discord', valid_tool_names={'terminal'})
    assert 'HOST ONLY' not in ''.join(system_prompt._context_files_part(agent, None, True))
    assert not any(source['label'] == 'AGENTS.md' for source in context_file_sources.context_file_sources_for_agent(agent))


def test_ssh_task_never_reads_local_instructions(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import context_file_sources, system_prompt
    from tools import terminal_tool
    from tools.builtin.files import tool as file_tools
    (tmp_path / 'AGENTS.md').write_text('HOST ONLY')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('TERMINAL_ENV', 'local')
    monkeypatch.setattr('terminal_backends.workspace_paths._bound_env_type', lambda task: None)
    monkeypatch.setattr(terminal_tool, '_resolve_container_task_id', lambda task: task)
    monkeypatch.setattr(terminal_tool, '_get_env_config', lambda: {'env_type': 'ssh'})
    def unavailable(*args, **kwargs):
        raise RuntimeError('remote unavailable')
    monkeypatch.setattr(file_tools, '_get_file_ops', unavailable)
    agent = SimpleNamespace(skip_context_files=False, _current_task_id='ssh-task', platform='discord', valid_tool_names={'terminal'})
    assert 'HOST ONLY' not in ''.join(system_prompt._context_files_part(agent, None, True))
    assert not any(source['label'] == 'AGENTS.md' for source in context_file_sources.context_file_sources_for_agent(agent))


def test_launch_artifact_task_cwd_is_not_explicit(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent.context_backend import local_task_context_cwd
    from tools import terminal_tool
    monkeypatch.setattr(terminal_tool, 'tool_session_cwd', lambda task: str(tmp_path))
    agent = SimpleNamespace(_current_task_id='desktop-task', _context_cwd_is_launch_artifact=True)
    assert local_task_context_cwd(agent) is None


def test_stamped_remote_backend_wins_over_misleading_class_name(monkeypatch):
    from types import SimpleNamespace
    from agent.context_backend import uses_backend_context
    from tools import terminal_tool
    class LocalProxyEnvironment:
        _hermes_backend_name = 'remote-plugin'
    monkeypatch.setattr('terminal_backends.workspace_paths._bound_env_type', lambda task: None)
    monkeypatch.setattr(terminal_tool, '_resolve_container_task_id', lambda task: task)
    monkeypatch.setitem(terminal_tool._active_environments, 'remote-plugin-task', LocalProxyEnvironment())
    assert uses_backend_context(SimpleNamespace(_current_task_id='remote-plugin-task'))


def test_desktop_explicit_workspace_replaces_launch_artifact(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import context_file_sources, system_prompt
    from tools import terminal_tool
    project = tmp_path / 'selected'
    project.mkdir()
    (project / 'AGENTS.md').write_text('SELECTED PROJECT')
    monkeypatch.setenv('TERMINAL_ENV', 'local')
    monkeypatch.setattr('terminal_backends.workspace_paths._bound_env_type', lambda task: None)
    monkeypatch.setattr(terminal_tool, '_resolve_container_task_id', lambda task: task)
    monkeypatch.setitem(terminal_tool._active_environments, 'desktop-selected', LocalEnvironment(cwd=str(project)))
    monkeypatch.setattr(terminal_tool, 'tool_session_cwd', lambda task: str(project))
    monkeypatch.setattr(terminal_tool, 'resolve_task_overrides', lambda task: {'cwd': str(project), 'cwd_source': 'session'})
    from tui_gateway.session_workdir import _register_session_cwd
    agent = SimpleNamespace(session_cwd=None, skip_context_files=False, _current_task_id='desktop-selected', platform='desktop', valid_tool_names={'terminal'}, _context_cwd_is_launch_artifact=True)
    session = {'agent': agent, 'cwd': str(project), 'explicit_cwd': False, 'source': 'desktop', 'session_key': 'desktop-selected'}
    _register_session_cwd(session)
    assert agent._context_cwd_is_launch_artifact
    assert 'SELECTED PROJECT' not in ''.join(system_prompt._context_files_part(agent, None, True))
    session['explicit_cwd'] = True
    _register_session_cwd(session)
    assert not agent._context_cwd_is_launch_artifact
    assert 'SELECTED PROJECT' in ''.join(system_prompt._context_files_part(agent, None, True))
    assert any(source['label'] == 'AGENTS.md' and str(project) in source['path'] for source in context_file_sources.context_file_sources_for_agent(agent))


def test_desktop_task_cd_replaces_launch_artifact(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import context_file_sources, system_prompt
    from tools import terminal_tool
    initial = tmp_path / 'initial'
    project = tmp_path / 'project'
    initial.mkdir()
    project.mkdir()
    (project / 'AGENTS.md').write_text('REAL TASK PROJECT')
    monkeypatch.setenv('TERMINAL_ENV', 'local')
    monkeypatch.setattr('terminal_backends.workspace_paths._bound_env_type', lambda task: None)
    monkeypatch.setattr(terminal_tool, '_resolve_container_task_id', lambda task: task)
    monkeypatch.setitem(terminal_tool._active_environments, 'desktop-task', LocalEnvironment(cwd=str(project)))
    monkeypatch.setattr(terminal_tool, 'tool_session_cwd', lambda task: str(project))
    monkeypatch.setattr(terminal_tool, 'resolve_task_overrides', lambda task: {'cwd': str(initial), 'cwd_source': 'process'})
    agent = SimpleNamespace(skip_context_files=False, _current_task_id='desktop-task', platform='desktop', valid_tool_names={'terminal'}, _context_cwd_is_launch_artifact=True)
    assert 'REAL TASK PROJECT' in ''.join(system_prompt._context_files_part(agent, None, True))
    assert any(source['label'] == 'AGENTS.md' and str(project) in source['path'] for source in context_file_sources.context_file_sources_for_agent(agent))


def test_local_task_cwd_wins_over_ambient_context_cwd(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import context_file_sources, system_prompt
    from tools import terminal_tool
    first = tmp_path / 'ambient'
    task_dir = tmp_path / 'task'
    first.mkdir()
    task_dir.mkdir()
    (first / 'AGENTS.md').write_text('AMBIENT RULE')
    (task_dir / 'AGENTS.md').write_text('TASK RULE')
    monkeypatch.setenv('TERMINAL_ENV', 'local')
    monkeypatch.setattr('terminal_backends.workspace_paths._bound_env_type', lambda task: None)
    monkeypatch.setattr(terminal_tool, '_resolve_container_task_id', lambda task: task)
    monkeypatch.setitem(terminal_tool._active_environments, 'local-cwd-task', LocalEnvironment(cwd=str(task_dir)))
    monkeypatch.setattr(terminal_tool, 'tool_session_cwd', lambda task: str(task_dir))
    monkeypatch.setattr(system_prompt, 'resolve_context_cwd', lambda **kwargs: first)
    monkeypatch.setattr('agent.runtime_cwd.resolve_context_cwd', lambda **kwargs: first)
    agent = SimpleNamespace(skip_context_files=False, _current_task_id='local-cwd-task', platform='discord', valid_tool_names={'terminal'})
    prompt = ''.join(system_prompt._context_files_part(agent, None, True))
    assert 'TASK RULE' in prompt and 'AMBIENT RULE' not in prompt
    sources = context_file_sources.context_file_sources_for_agent(agent)
    assert any(source['label'] == 'AGENTS.md' and str(task_dir) in source['path'] for source in sources)


def test_system_prompt_uses_task_environment(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import system_prompt, prompt_builder
    from tools.builtin.files import tool as file_tools

    project = tmp_path / 'backend'
    project.mkdir()
    (project / 'AGENTS.md').write_text('backend-only rule')
    env = LocalEnvironment(cwd=str(project))
    calls = []
    monkeypatch.setattr('terminal_backends.workspace_paths._uses_container_paths', lambda task, **kwargs: True)
    monkeypatch.setattr(file_tools, '_get_file_ops', lambda task_id: calls.append(task_id) or ShellFileOperations(env))
    monkeypatch.setattr(file_tools, '_resolve_base_dir', lambda task_id: project)
    agent = SimpleNamespace(skip_context_files=False, _current_task_id='actual-task', platform='discord', valid_tool_names={'terminal'})
    result = system_prompt._context_files_part(agent, None, True)
    assert 'backend-only rule' in ''.join(result)
    assert calls == ['actual-task']


def test_context_rediscovers_backend_sources(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import context_file_sources, prompt_builder, system_prompt
    from tools.builtin.files import tool as file_tools

    project = tmp_path / 'backend'
    project.mkdir()
    (project / 'AGENTS.md').write_text('backend-only rule')
    env = LocalEnvironment(cwd=str(project))
    calls = []
    monkeypatch.setattr('terminal_backends.workspace_paths._uses_container_paths', lambda task, **kwargs: True)
    monkeypatch.setattr(file_tools, '_get_file_ops', lambda task_id: calls.append(task_id) or ShellFileOperations(env))
    monkeypatch.setattr(file_tools, '_resolve_base_dir', lambda task_id: project)
    agent = SimpleNamespace(skip_context_files=False, _current_task_id='task', platform='discord', valid_tool_names={'terminal'})
    system_prompt._context_files_part(agent, None, True)
    (project / 'AGENTS.md').unlink()
    (project / 'CLAUDE.md').write_text('current backend rule')
    sources = context_file_sources.context_file_sources_for_agent(agent)
    assert any(src['label'] == 'CLAUDE.md' and src['loaded'] for src in sources)
    assert calls == ['task', 'task']


def test_backend_failure_does_not_load_host_project(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import prompt_builder, system_prompt
    from tools.builtin.files import tool as file_tools

    (tmp_path / 'AGENTS.md').write_text('HOST ONLY')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('terminal_backends.workspace_paths._uses_container_paths', lambda task, **kwargs: True)
    def failed(task_id):
        raise RuntimeError('backend offline')
    monkeypatch.setattr(file_tools, '_get_file_ops', failed)
    agent = SimpleNamespace(skip_context_files=False, _current_task_id='task', platform='discord', valid_tool_names={'terminal'})
    assert 'HOST ONLY' not in ''.join(system_prompt._context_files_part(agent, None, True))


def test_backend_keeps_soul_when_not_already_loaded(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from agent import prompt_builder, system_prompt
    from tools.builtin.files import tool as file_tools

    project = tmp_path / 'project'
    project.mkdir()
    (project / 'AGENTS.md').write_text('PROJECT RULE')
    env = LocalEnvironment(cwd=str(project))
    monkeypatch.setattr('terminal_backends.workspace_paths._uses_container_paths', lambda task, **kwargs: True)
    monkeypatch.setattr(prompt_builder, 'load_soul_md', lambda *a, **kw: 'SOUL RULE')
    monkeypatch.setattr(file_tools, '_get_file_ops', lambda task_id: ShellFileOperations(env))
    monkeypatch.setattr(file_tools, '_resolve_base_dir', lambda task_id: project)
    monkeypatch.setattr(system_prompt, '_agent_home', lambda agent: tmp_path)
    agent = SimpleNamespace(skip_context_files=False, _current_task_id='task', platform='discord', valid_tool_names={'terminal'})
    prompt = ''.join(system_prompt._context_files_part(agent, None, False))
    assert 'PROJECT RULE' in prompt and 'SOUL RULE' in prompt


def test_real_docker_task_environment_prompt_and_manifest(monkeypatch):
    from types import SimpleNamespace
    from agent import prompt_builder, system_prompt, context_file_sources
    from tools.builtin.files import tool as file_tools
    from tools import terminal_tool
    from terminal_backends.docker import DockerEnvironment

    task_id = 'context-test-real-task'
    env = DockerEnvironment(image='hermes-agent-harness:latest', cwd='/workspace', task_id=task_id,
                            network=False, persist_across_processes=False)
    try:
        assert env.execute("mkdir -p /workspace && printf 'actual task instruction' > /workspace/AGENTS.md", timeout=20)['returncode'] == 0
        monkeypatch.setitem(terminal_tool._active_environments, task_id, env)
        monkeypatch.setattr(terminal_tool, '_resolve_container_task_id', lambda value: value)
        monkeypatch.setenv('TERMINAL_ENV', 'docker')
        monkeypatch.setenv('TERMINAL_CWD', '/workspace')
        file_tools._file_ops_cache.pop(task_id, None)
        agent = SimpleNamespace(skip_context_files=False, _current_task_id=task_id, platform='discord', valid_tool_names={'terminal'})
        prompt = ''.join(system_prompt._context_files_part(agent, None, True))
        assert 'actual task instruction' in prompt
        assert file_tools._get_file_ops(task_id).env is env
        assert any(src['label'] == 'AGENTS.md' and src['loaded'] for src in context_file_sources.context_file_sources_for_agent(agent))
    finally:
        file_tools._file_ops_cache.pop(task_id, None)
        env.cleanup(force_remove=True)
