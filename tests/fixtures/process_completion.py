"""Isolated process registry, canonical SQLite session and events shared by delivery tests."""


def _rig(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from terminal_backends.process_registry import ProcessRegistry

    registry = ProcessRegistry()
    registry._completions_restored = True
    monkeypatch.setattr("terminal_backends.process_registry.process_registry", registry)
    store = open_persistence(profile_scope(home=tmp_path))
    agent = AIAgent(session_db=store, persistence=store,
                    model="test-model", provider="openai-compat", api_key="test",
                    base_url="http://127.0.0.1:1/v1", max_iterations=4,
                    quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent._active_turn_id = "turn-a"
    agent._process_owner_task_ids = {"owner-a"}
    return agent, registry


def _complete(registry, ident, *, code=0, owner="owner-a"):
    from terminal_backends.process_registry import ProcessSession
    session = ProcessSession(id=ident, command=f"run {ident}", owner_task_id=owner,
                             session_key="owner-a", started_at=123,
                             notify_on_complete=True, output_buffer=f"OUTPUT {ident}")
    registry._running[ident] = session
    registry._finish_exited(session, code)
    return session
