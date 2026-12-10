"""Webhook prompts use the Docker task workspace without host cwd warnings."""
from types import SimpleNamespace
from uuid import uuid4


def test_webhook_prompt_uses_container_workspace_without_host_cwd_warning(monkeypatch, caplog):
    from agent import system_prompt, prompt_builder
    from terminal_backends.docker import DockerEnvironment
    from tools.builtin.files import tool as file_tools
    from tools import terminal_tool

    task = 'webhook-cwd-' + uuid4().hex
    env = DockerEnvironment(image='hermes-agent-harness:latest', cwd='/workspace', task_id=task,
                            network=False, persist_across_processes=False)
    try:
        assert env.execute("printf 'CONTAINER PROJECT RULE' > /workspace/AGENTS.md", timeout=20)['returncode'] == 0
        monkeypatch.setenv('TERMINAL_ENV', 'docker')
        monkeypatch.setenv('TERMINAL_CWD', '/workspace')
        monkeypatch.setitem(terminal_tool._active_environments, task, env)
        monkeypatch.setattr(terminal_tool, '_resolve_container_task_id', lambda value: value)
        monkeypatch.setattr(prompt_builder, '_probe_remote_backend', lambda kind: None)
        agent = SimpleNamespace(load_soul_identity=False, skip_context_files=False,
            valid_tool_names={'terminal', 'read_file', 'skill_view', 'skills_list'},
            _task_completion_guidance=False, _tool_use_enforcement=False, _environment_probe=False,
            _kanban_worker_guidance='', _memory_store=None, _memory_manager=None, model='test',
            provider='test', platform='webhook', pass_session_id=False, session_id='trace', _current_task_id=task)
        parts = system_prompt.build_system_prompt_parts(agent)
        assert 'CONTAINER PROJECT RULE' in parts['context']
        assert 'TERMINAL_CWD does not exist: /workspace' not in caplog.text
    finally:
        file_tools._file_ops_cache.pop(task, None)
        env.cleanup(force_remove=True)
